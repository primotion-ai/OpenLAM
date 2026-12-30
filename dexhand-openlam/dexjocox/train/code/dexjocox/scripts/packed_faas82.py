"""CPU-only FAAS window batching with one transfer per field and a per-rank text bank."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader
import feature_cache as fc


class PackedWindows:
    def __init__(self, reader, cache, frame_root, labels=None):
        self.labels = labels
        self.rows = reader.rows
        self.video = cache.path/'video'
        self.constants = cache.manifest['constants']
        self.ends = reader.ends
        self.starts = np.concatenate(([0], self.ends[:-1]))
        self.prompts = sorted({row['prompt'] for row in reader.rows})
        self.prompt_ids = np.array([self.prompts.index(row['prompt']) for row in reader.rows])
        assert reader.stride == 1 and reader.dim == 82
        for name,digest in json.loads((frame_root/'complete.json').read_text()).items():
            if hashlib.sha256((reader.root/name).read_bytes()).hexdigest() != digest:
                raise ValueError('Frame cache source changed: '+name)
        self.frames = {k:np.load(frame_root/(k+'.npy'), mmap_mode='r') for k in ('action','action_mask','state','state_mask')}
        assert all(v.shape==(int(self.ends[-1]),82) for v in self.frames.values())

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self,index):
        return index

    def collate(self, indices):
        idx = np.asarray(indices)
        ep = np.searchsorted(self.ends,idx,side='right')
        positions = idx[:,None]+np.arange(32)
        valid = positions < self.ends[ep,None]
        safe = np.minimum(positions,self.ends[ep,None]-1)
        output = {}
        for k in ('action','action_mask'):
            array = self.frames[k][safe]
            array[~valid] = 0
            output[k] = torch.from_numpy(array)
        for src,dst in [('state','proprio'),('state_mask','proprio_mask')]:
            output[dst] = torch.from_numpy(self.frames[src][idx,None,:])
        output['video_mask'] = torch.from_numpy(idx[:,None]+np.arange(0,33,4)<self.ends[ep,None])
        clips = {k:[] for k in fc.TENSOR_KEYS}
        for index in indices:
            shard,offset = divmod(int(index),fc.CHUNK)
            with safe_open(self.video/f'{shard:06d}.safetensors',framework='pt') as f:
                for k in clips:
                    clips[k].append(f.get_slice(k)[offset:offset+1])
        for k, tensors in clips.items():
            output[k] = torch.cat(tensors)
        if self.labels is not None:
            starts = idx - self.starts[ep]
            windows = [self.labels.get(self.rows[e], int(start)) for e, start in zip(ep, starts)]
            targets, valid = zip(*windows)
            output['la_targets'] = torch.from_numpy(np.stack(targets))
            output['la_valid'] = torch.from_numpy(np.stack(valid))
        output['prompt_ids'] = self.prompt_ids[ep].tolist()
        return output


def text_bank(path,prompts,device):
    rows = [load_file(str(path/'text'/(fc.prompt_key(p)+'.safetensors'))) for p in prompts]
    return {k:torch.cat([r[k] for r in rows]).to(device) for k in ('context','seq_lens')}


def install(trainer):
    original_build = trainer.build_dataloader
    original_compute = trainer.compute_loss
    original_batch = fc.batch_preprocessed

    def build(self,batch_size):
        base = original_build(self,batch_size)
        cache = self.dataset.feature_cache
        packed = PackedWindows(self.dataset.reader,cache,Path(os.environ['DEXJOCO_FRAME_CACHE']),
                               getattr(self.dataset, 'labels', None))
        self._packed_windows = packed
        return DataLoader(packed,batch_size=batch_size,sampler=base.sampler,generator=base.generator,
                          worker_init_fn=base.worker_init_fn,num_workers=base.num_workers,
                          prefetch_factor=1 if base.num_workers else None,
                          persistent_workers=bool(base.num_workers),pin_memory=False,collate_fn=packed.collate)

    def compute(self,batch):
        packed = self._packed_windows
        ids = batch['prompt_ids']
        device = self.accelerator.device
        if not hasattr(self,'_text_bank'):
            self._text_bank = text_bank(self.dataset.feature_cache.path,packed.prompts,device)
        idx = torch.tensor(ids,device=device)
        features = dict(packed.constants)
        features.update({k:batch[k] for k in fc.TENSOR_KEYS})
        features.update({k:v.index_select(0,idx) for k,v in self._text_bank.items()})
        samples = []
        for i, key in enumerate(ids):
            row = {k:batch[k][i] for k in ('action','action_mask','proprio','proprio_mask','video_mask')}
            row.update(video=[None]*9,first_frame_image=[None],vace_video=None,prompt=packed.prompts[key],_feature_cache=features)
            samples.append(row)
        if packed.labels is not None:
            return original_compute(self, samples, la_batch=(batch['la_targets'], batch['la_valid']))
        return original_compute(self,samples)

    def preprocessed(samples,device,dtype):
        features=samples[0]['_feature_cache']
        if features['input_latents'].shape[0]==len(samples) and all(s['_feature_cache'] is features for s in samples):
            return {k:v.to(device=device,dtype=dtype if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v for k,v in features.items()}
        return original_batch(samples,device,dtype)

    from accelerate.data_loader import DataLoaderShard
    original_iter=DataLoaderShard.__iter__
    def timed_iter(self):
        it=iter(original_iter(self))
        i=0
        while True:
            before=time.monotonic()
            try:
                batch=next(it)
            except StopIteration:
                return
            if i<64:
                path=Path(os.environ['OPENWAM_RUN_ROOT'])/('input-rank-'+os.environ['RANK']+'.jsonl')
                with path.open('a') as f: f.write(json.dumps([i+1,time.monotonic()-before])+chr(10))
            yield batch
            i+=1
    DataLoaderShard.__iter__=timed_iter
    fc.batch_preprocessed=preprocessed
    trainer.build_dataloader=build
    trainer.compute_loss=compute
