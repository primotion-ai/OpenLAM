"""Plan one evaluation, serve a policy or run one simulator job. Defaults to dry run."""
import argparse
from collections import OrderedDict
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
from cases import DEXJOCOX, ROOT, KEYS, cases

BENCH = ROOT/'benchmarks'
RUNTIME = ROOT/'runtime'
OFFICIAL = BENCH/'official'
FIELDS = {'libero':'suite task', 'libero_plus':'suite task', 'libero_ood':'suite task seed_id',
          'libero_pro':'suite task', 'vlabench':'track task episode',
          'robotwin':'condition task', 'dexjocox':'task hand trial'}
LIBS = {'libero':'LIBERO_ROOT','libero_ood':'LIBERO_OOD_ROOT',
        'libero_pro':'LIBERO_PRO_ROOT','libero_plus':'LIBERO_PLUS_PATH'}


def checkpoint_path(source, name, filename=None):
    """Keep the parent of a symlink as the location of the model assets."""
    source = source.expanduser().absolute()
    if source.suffix == '.safetensors' and not source.is_dir():
        if filename:
            raise ValueError('Use either a checkpoint file or a directory with --ckpt-name')
        return source
    model = 'libero' if name in LIBS else name
    folder = source
    if not (source / 'config.yaml').is_file() and (source / model).is_dir():
        folder = source / model
    if filename:
        if Path(filename).name != filename or not filename.endswith('.safetensors'):
            raise ValueError('--ckpt-name must be a .safetensors filename')
        return folder / filename
    files = sorted(p for p in folder.glob('*.safetensors') if p.is_file())
    if len(files) == 1:
        return files[0]
    if not files:
        raise ValueError(f'No .safetensors files in {folder}. Pass --ckpt /path/to/model.safetensors')
    numbered = []
    for path in files:
        match = re.fullmatch(r'checkpoint_step_(\d+)\.safetensors', path.name)
        if not match:
            raise ValueError(f'Multiple model files in {folder}. Select one with --ckpt')
        numbered.append((int(match[1]), path))
    return max(numbered)[1]


def jobs(name):
    records = cases(name)
    unique = OrderedDict()
    for r in records:
        params = {k:r[k] for k in FIELDS[name].split()}
        unique.setdefault(tuple(params.values()), params)
    return list(unique.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=KEYS)
    p.add_argument('action', choices=['plan','serve','client'])
    p.add_argument('--ckpt', '--weights', dest='weights', type=Path,
                   help='Server checkpoint file, its directory, or the root containing benchmark folders')
    p.add_argument('--ckpt-name', help='Choose a .safetensors file inside the selected model directory')
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--port', type=int, default=8848)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--job', type=int, default=0)
    p.add_argument('--count', action='store_true', help='With plan, print only the number of jobs')
    p.add_argument('--implicit-replay', action='store_true')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    name = a.name
    if a.action == 'plan':
        planned = jobs(name)
        print(len(planned) if a.count else json.dumps(planned,indent=2))
        return
    if a.count:
        p.error('--count is available for plan only')
    server = a.action == 'serve'
    if server:
        try:
            default_weights = (DEXJOCOX if name == 'dexjocox' else ROOT) / 'weights'
            checkpoint = checkpoint_path(a.weights or default_weights, name, a.ckpt_name)
        except ValueError as exc:
            p.error(str(exc))
        folder = checkpoint.parent
        ck = ['--ckpt-dir',folder,'--ckpt-name',checkpoint.name]
        print(f'Checkpoint: {checkpoint}', file=sys.stderr, flush=True)
    bench = DEXJOCOX if name == 'dexjocox' else BENCH/name
    port, gpu = str(a.port), str(a.gpu)
    if not (1024 <= a.port <= 65535) or a.gpu < 0:
        p.error('Check port and GPU index')
    opts = ['--port',port]
    work = a.out.resolve()/name
    d = work/('server' if server else f'job_{a.job:05d}')
    env = os.environ.copy()
    tasks = jobs(name) if not server else []
    if not server and not 0 <= a.job < len(tasks):
        p.error('Requested job is outside the evaluation grid')
    if a.implicit_replay:
        if server or name != 'vlabench':
            p.error('Replay applies to VLABench clients only')
        if a.execute:
            previous = d/'episode.json'
            if not previous.is_file():
                p.error('Run the native episode first')
            native = json.loads(previous.read_text())
            identity = native.get('identity', {})
            job = tasks[a.job]
            if (native.get('status')!='complete' or native.get('official_excluded') is not True
                    or identity.get('seed') != int(cases(name)[a.job]['seed'])
                    or 'physics' in identity
                    or any(str(identity.get(k))!=v for k,v in job.items())):
                p.error('Only an excluded native episode with the same scene can be replayed')
        d = work/f'replay_{a.job:05d}'
    if not server:
        r = tasks[a.job]
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', OPENWAM_RUN_ROOT=str(d), WANDB_MODE='disabled')
    if server:
        env.setdefault('OPENWAM_FOUNDATION',str(folder/'assets/foundation'))
    cwd = d
    args = []
    paths = [RUNTIME,RUNTIME/'src',BENCH/'libero_plus']
    config = None

    def dep(key):
        if key in env and Path(env[key]).expanduser().is_dir():
            val = Path(env[key]).expanduser().resolve()
            env[key] = str(val)
            return val
        if a.execute:
            p.error(f'Set {key} to the local checkout')
        return Path('$'+key)

    if name in LIBS:
        if server:
            if name == 'libero_pro':
                env['PRO_RECEIPT'] = str(d/'pro_seed.json')
            else:
                env['SEED_RECEIPT'] = str(d/'seed.json')
            args = [bench/'server.py',*ck,'--host','127.0.0.1',*opts,'--device','cuda:0',
                    '--denoise-steps','10','--denoise-mode','sync','--inference-mode','sync',
                    '--inference-horizon','10','--compile-enabled','false',
                    'optimization.dit_cache.enabled=false','optimization.decode_video=false']
        else:
            repo = dep(LIBS[name])
            paths.insert(0,repo)
            env.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=gpu,
                       LIBERO_CONFIG_PATH=str(d/'config'), LIBERO_PLUS_CONFIG_ROOT=str(d/'config'))
            if name in ('libero_ood','libero_pro'):
                paths.insert(1,dep('VPP2_ROOT')/'src')
            if name == 'libero_plus':
                args = [bench/'single_eval.py','--config',bench/'policy_config.yml','--suite',r['suite'],
                        '--task-id',r['task'],'--host','127.0.0.1',*opts,'--trial-start','0',
                        '--num-trials','1','--seed','10000','--result-dir',d/'attempt']
            else:
                core = repo/('liberopro/liberopro' if name=='libero_pro' else 'libero/libero')
                config = dict(benchmark_root=core, bddl_files=core/'bddl_files', assets=core/'assets',
                              init_states=core/'init_files',datasets=core.parent/'datasets')
                args = [bench/'client.py','--suite',r['suite'],'--task',r['task'],*opts,'--output',d]
                if name == 'libero_ood':
                    args += ['--seed-id',r['seed_id']]
    elif name == 'vlabench':
        if server:
            args = [bench/'server.py',*ck,'--gpu',gpu,*opts,'--receipt-dir',d]
        else:
            repo = dep('VLABENCH_REPO')
            paths.insert(0,repo)
            env.update(MUJOCO_EGL_DEVICE_ID=gpu)
            args = [bench/'client.py','--track',r['track'],'--task',r['task'],'--episode',r['episode'],
                    *opts,'--output',d/'episode.json']
            if a.implicit_replay:
                args.append('--implicit-replay')
    elif name == 'robotwin':
        if server:
            paths.insert(0,bench)
            env['P2_OFFICIAL_ROOT'] = str(OFFICIAL)
            args = ['-m','p2_eval.serve','--bench','robotwin',*ck,
                    '--gpu',gpu,*opts,'--receipt',d/'server.json']
        else:
            cwd = dep('ROBOTWIN_PATH')
            paths = [OFFICIAL,OFFICIAL/'benchmarks/robotwin']
            env.update(ROBOTWIN_RUNTIME_ROOT=str(d/'runtime'), ROBOTWIN_LOG_ROOT=str(d/'logs'),
                       ROBOTWIN_PYTHON=sys.executable, ROBOTWIN_INSTRUCTION_TYPE='unseen')
            for key in ['ROBOTWIN_SKIP_VERSION_CHECK','ROBOTWIN_ENABLE_PLANNER_FALLBACK',
                        'ROBOTWIN_TEST_NUM','ROBOTWIN_STEP_LIMIT','POLICY_CONFIG_PATH']:
                env.pop(key,None)
            variant = 'clean' if r['condition']=='Clean' else 'random'
            mp = bench/'scenes'/variant/r['task']/'episode_manifest.json'
            args = [bench/'client.py','labtasker','--task',r['task'],'--mode',
                    'demo_clean' if variant=='clean' else 'demo_randomized','--policy-config',bench/'robotwin-policy.yml',
                    '--total-episodes','100','--instruction-type','unseen','--operation','run_eval',
                    '--host','127.0.0.1',*opts,'--episode-start','0','--num-episodes','100',
                    '--manifest-file',mp,
                    '--result-file',d/'results.json','--progress-file',d/'progress.json']
    elif name == 'dexjocox':
        cwd = bench
        pkg = bench/'package'
        paths = [bench/'scripts',pkg,pkg/'src',pkg/'benchmarks/dexjocox/la4096',pkg/'dexjocox/scripts',
                 dep('DEXJOCOX_ROOT')/'evaluation']
        env.update(P2_PACKAGE=str(pkg),
                   OPENWAM_TEXT_CACHE='1',OPENWAM_FAST_INPUT='1',OPENWAM_SDPA_CUDNN='1',OPENWAM_FUSED_ROPE='1',
                   OPENWAM_MIXED_ATTN_CKPT='0',OPENWAM_COMPILE_BLOCKS='1',OPENWAM_FAST_CAT='1',
                   OPENWAM_VAE_FULLCLIP='0',OPENWAM_COMPILE_VAE='0',OPENWAM_CONTEXT_TRUNC='0',
                   MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',TORCHINDUCTOR_COMPILE_THREADS='1')
        if server:
            args = [bench/'scripts/server.py',d,'--ckpt',checkpoint]
        else:
            uri = json.loads((work/'server/ready.json').read_text())['server'] if a.execute else 'ws://127.0.0.1:<ready.json>'
            args = [bench/'scripts/episode.py','--server',uri,'--hand',r['hand'],'--task',r['task'],
                    '--seed',r['trial'],'--output',d]
    env['PYTHONPATH'] = os.pathsep.join([str(p) for p in paths]+[p for p in env.get('PYTHONPATH','').split(os.pathsep) if p])
    cmd = [sys.executable,'-B',*map(str,args)]
    print(shlex.join(cmd),flush=True)
    if not a.execute:
        return
    d.mkdir(parents=True,exist_ok=False)
    if config:
        (d/'config').mkdir()
        (d/'config/config.yaml').write_text(json.dumps(config,default=str))
    if name=='robotwin' and not server:
        (d/'runtime').mkdir()
        (d/'logs').mkdir()
    subprocess.run(cmd, check=True, cwd=cwd,env=env)


if __name__=='__main__':
    main()
