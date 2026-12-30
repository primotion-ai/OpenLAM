"""Rebuild native-action LIBERO EEF10 in the original 1693-episode alignment."""
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

VERSION = 'libero-native-delta-eef10-rebuild-v1'
CAMERAS = ('observation.images.image', 'observation.images.wrist_image')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def native_eef10(state, action):
    state, action = np.asarray(state, np.float32), np.asarray(action, np.float32)
    if state.shape != (len(action), 8) or action.shape[1:] != (7,):
        raise ValueError('Expected raw LIBERO state8 / action7')
    if not (np.isfinite(state).all() and np.isfinite(action).all()):
        raise ValueError('Nonfinite source state/action')
    if not np.isin(action[:, 6], [0., 1.]).all():
        raise ValueError('Expected the selected LeRobot binary open-scale action gripper')
    def rot6d(v):
        m = Rotation.from_rotvec(v.astype(np.float64)).as_matrix()
        return np.concatenate((m[:, :, 0], m[:, :, 1]), axis=1).astype(np.float32)
    # Achieved state and normalized controller delta are separate quantities.
    # Do not multiply the native command by controller position/rotation scales.
    width = state[:, 6:7].astype(np.float64)-state[:, 7:8].astype(np.float64)
    grip = np.clip(2*width/.08-1, -1, 1).astype(np.float32)
    s = np.concatenate((state[:, :3], rot6d(state[:, 3:6]), grip), axis=1)
    a = np.concatenate((action[:, :3], rot6d(action[:, 3:6]), 2*action[:, 6:7]-1), axis=1)
    return s, a


def inventory(raw, alignment):
    if (set(alignment) != {str(i) for i in range(1693)}
            or sum(r['length'] for r in alignment.values()) != 273465
            or len({(r['variant'], r['episode_id']) for r in alignment.values()}) != 1693):
        raise ValueError('Changed LIBERO episode alignment')
    source = {}
    for variant in sorted({r['variant'] for r in alignment.values()}):
        root = raw/variant
        info = json.loads((root/'meta/info.json').read_text())
        rows = [json.loads(line) for line in (root/'meta/episodes.jsonl').read_text().splitlines()]
        if info['splits'] != {'train': f"0:{info['total_episodes']}"}:
            raise ValueError('Unexpected source split; never silently drop episodes')
        if {r['episode_index'] for r in rows} != {r['episode_id'] for r in alignment.values() if r['variant']==variant}:
            raise ValueError('Alignment does not cover the complete source suite')
        source[variant] = (info, {r['episode_index']: r for r in rows})
    records = []
    for i in range(1693):
        r = alignment[str(i)]
        info, episodes = source[r['variant']]
        ep = r['episode_id']; meta = episodes[ep]
        if meta['length'] != r['length'] or len(meta['tasks']) != 1:
            raise ValueError('Source length/prompt is ambiguous')
        fmt = dict(episode_chunk=ep//info['chunks_size'], episode_index=ep)
        path = raw/r['variant']/info['data_path'].format(**fmt)
        videos = {c: raw/r['variant']/info['video_path'].format(**fmt,video_key=c) for c in CAMERAS}
        for p in (path, *videos.values()):
            if not p.is_file(): raise FileNotFoundError(p)
        records.append(dict(index=i, source=r, prompt=meta['tasks'][0], path=path, videos=videos))
    return records, source


def prepare():
    raw = Path(os.environ['LIBERO_RAW_ROOT'])
    output = Path(os.environ['LIBERO_DATA_ROOT'])
    alignment_path = Path(os.environ['LIBERO_LA_ALIGNMENT'])
    alignment = json.loads(alignment_path.read_text())
    records, source = inventory(raw, alignment)
    contract = dict(version=VERSION, alignment_sha256=sha(alignment_path),
                    metadata={v: {f:sha(raw/v/'meta'/f) for f in ('info.json','episodes.jsonl','tasks.jsonl')}
                              for v in source})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix('.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = output/'meta/REBUILD_SUCCESS.json'
        if ready.is_file():
            saved = json.loads(ready.read_text())
            if saved['contract'] != contract or any(sha(output/p)!=h for p,h in saved['files'].items()):
                raise ValueError('Rebuilt LIBERO metadata or source selection changed')
            for r in records:
                p=output/f"data/chunk-000/file-{r['index']:06d}.parquet"
                receipt=json.loads((output/f"receipts/{r['index']:06d}.json").read_text())
                if sha(p)!=receipt['output_sha256'] or sha(r['path'])!=receipt['source_sha256']:
                    raise ValueError(f'Changed numeric episode: {p}')
            print('[LIBERO] reuse complete native EEF10 data: 1693 episodes / 273465 frames',flush=True)
            return
        # Keep interrupted work under a dedicated directory; publish only after validation.
        if output.exists():
            raise FileExistsError(f'Unverified directory exists: {output}; choose a fresh LIBERO_DATA_ROOT')
        work = output.with_name(output.name+'.building')
        work.mkdir(exist_ok=True)
        contract_path=work/'contract.json'
        if contract_path.is_file() and json.loads(contract_path.read_text())!=contract:
            raise ValueError('Partial conversion belongs to a different source/alignment')
        write_json(contract_path,contract)
        tasks = list(dict.fromkeys(r['prompt'] for r in records))
        task_ids = {p:i for i,p in enumerate(tasks)}
        episodes=[]; offset=0
        for r in records:
            i, n = r['index'], r['source']['length']
            path=work/f'data/chunk-000/file-{i:06d}.parquet'
            receipt=work/f'receipts/{i:06d}.json'
            source_sha=sha(r['path'])
            if path.is_file() and receipt.is_file():
                old=json.loads(receipt.read_text())
                if old['source_sha256']!=source_sha or old['output_sha256']!=sha(path):
                    raise ValueError(f'Changed partial conversion: {path}')
            else:
                table=pq.read_table(r['path'])
                if (len(table)!=n or not np.array_equal(table['frame_index'].to_numpy(),np.arange(n))
                        or not np.all(table['episode_index'].to_numpy()==r['source']['episode_id'])):
                    raise ValueError(f'Noncontiguous or mismatched episode: {r["path"]}')
                state,action=native_eef10(table['observation.state'].to_pylist(),table['action'].to_pylist())
                payload=pa.table({'observation.state':pa.array(state.tolist(),type=pa.list_(pa.float32(),10)),
                    'action':pa.array(action.tolist(),type=pa.list_(pa.float32(),10)),
                    'frame_index':np.arange(n,dtype=np.int64),'episode_index':np.full(n,i,dtype=np.int64),
                    'index':np.arange(offset,offset+n,dtype=np.int64),
                    'task_index':np.full(n,task_ids[r['prompt']],dtype=np.int64),
                    'timestamp':table['timestamp']})
                path.parent.mkdir(parents=True,exist_ok=True)
                temp=path.with_suffix('.tmp');pq.write_table(payload,temp);temp.replace(path)
                write_json(receipt,dict(source=r['source'],source_sha256=source_sha,output_sha256=sha(path)))
            row=dict(episode_index=i,length=n,tasks=[r['prompt']],dataset_from_index=offset,dataset_to_index=offset+n)
            row.update({'data/chunk_index':0,'data/file_index':i})
            for cam, target in r['videos'].items():
                link=work/f'videos/{cam}/chunk-000/file-{i:06d}.mp4'
                link.parent.mkdir(parents=True,exist_ok=True)
                if link.is_symlink():
                    if link.resolve()!=target.resolve(): raise ValueError(f'Wrong video link: {link}')
                else: link.symlink_to(os.path.relpath(target,link.parent))
                row.update({f'videos/{cam}/chunk_index':0,f'videos/{cam}/file_index':i})
            episodes.append(row);offset+=n
            if i%100==0: print(f'[LIBERO conversion] {i+1}/1693 episodes',flush=True)
        meta=work/'meta';(meta/'episodes/chunk-000').mkdir(parents=True,exist_ok=True)
        pd.DataFrame(episodes).to_parquet(meta/'episodes/chunk-000/file-000.parquet',index=False)
        pd.DataFrame({'task_index':range(len(tasks))},index=tasks).to_parquet(meta/'tasks.parquet')
        info=dict(next(iter(source.values()))[0])
        info.update(codebase_version='v3.0',total_episodes=1693,total_frames=offset,total_tasks=len(tasks),
                    total_videos=3386,splits={'train':'0:1693'},
                    data_path='data/chunk-{chunk_index:03d}/file-{file_index:06d}.parquet',
                    video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:06d}.mp4')
        for key in ('action','observation.state'):
            info['features'][key]=dict(dtype='float32',shape=[10],names=None)
        write_json(meta/'info.json',info)
        write_json(meta/'conversion.json',dict(output_representation='native_delta_eef10',
            gripper_convention='minus1_closed_plus1_open',source_contract=contract,
            action_semantics='native delta xyz; rot6d(Exp(native delta axis-angle)); 2*binary_open-1',
            state_semantics='achieved xyz; rot6d(Exp(achieved axis-angle)); clip(2*(finger0-finger1)/0.08-1)'))
        from openwam.dataloader.utils.stats_computation.libero_stats_computation import build_and_save_libero_stats
        build_and_save_libero_stats(work)
        from latent16.cached_video import NumericLiberoDataset
        # reader_config expects the final directory; use the same official preset with this work path.
        import yaml
        cfg=yaml.safe_load((Path(os.environ['OPENWAM_MAIN'])/'configs/dataloader/libero.yaml').read_text())
        cfg.pop('type');cfg['dataset_dir']=str(work)
        reader=NumericLiberoDataset(**cfg)
        if len(reader)!=273465 or len(reader._eps_df)!=1693: raise ValueError('Reader dropped training episodes')
        for i in (0,len(reader)//2,len(reader)-1): reader[i]
        files={str(p.relative_to(work)):sha(p) for p in meta.rglob('*') if p.is_file()}
        write_json(work/'meta/REBUILD_SUCCESS.json',dict(contract=contract,files=files))
        work.rename(output)
        print(f'[LIBERO] published complete EEF10 dataset: {output}',flush=True)


if __name__=='__main__': prepare()
