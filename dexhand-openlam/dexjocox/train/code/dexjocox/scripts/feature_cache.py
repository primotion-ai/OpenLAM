"""Exact frozen-preprocessor cache; no action/noise/loss changes.

Only activated with DEXJOCO_FEATURE_CACHE. Incomplete caches fail closed.
"""
import hashlib
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open

VERSION = 1
CHUNK = 128
TENSOR_KEYS = ('input_latents', 'first_frame_latents')


def visual_identity(reader):
    # Shared across native80 and faas82; excludes their different action tensors.
    rows = [{k:r[k] for k in ('steps','videos','prompt','hand')} for r in reader.rows]
    payload = dict(version=VERSION, rows=rows, stride=reader.stride,
                   offsets=list(range(0,33,4)), height=384, width=320)
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def prompt_key(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


class FeatureCache:
    def __init__(self, path, reader, require_complete=True):
        self.path = Path(path)
        self.manifest = json.loads((self.path/'manifest.json').read_text())
        if self.manifest['visual_identity'] != visual_identity(reader):
            raise ValueError('Feature cache dataset/window identity mismatch')
        root = Path(__file__).resolve().parents[1]
        for name,digest in self.manifest['source_hashes'].items():
            if name == "reports/model-assets.json":
                # This private inventory describes the original machine's weights.
                continue
            source = Path(os.environ["OPENWAM_MAIN"]) / name.removeprefix("reference/OpenWAM/") if name.startswith("reference/OpenWAM/") else root / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Feature cache provenance mismatch: {name}')
        if require_complete and not (self.path/'COMPLETE.json').is_file():
            raise ValueError('Feature cache is not complete; online fallback is forbidden')
        self.text = {}

    def get(self, index, prompt):
        shard, offset = divmod(index,CHUNK)
        with safe_open(self.path/'video'/f'{shard:06d}.safetensors',framework='pt',device='cpu') as f:
            result = {k:f.get_slice(k)[offset:offset+1] for k in TENSOR_KEYS}
        key = prompt_key(prompt)
        if key not in self.text:
            with safe_open(self.path/'text'/f'{key}.safetensors',framework='pt',device='cpu') as f:
                self.text[key] = {k:f.get_tensor(k) for k in ('context','seq_lens')}
        return {**self.manifest['constants'], **result, **self.text[key]}


def batch_preprocessed(samples, device, dtype):
    rows = [s['_feature_cache'] for s in samples]
    output = {}
    for k,v in rows[0].items():
        if torch.is_tensor(v):
            t = torch.cat([r[k] for r in rows],dim=0)
            output[k] = t.to(device=device,dtype=dtype if t.is_floating_point() else t.dtype)
        else:
            if any(r[k] != v for r in rows):
                raise ValueError(f'Inconsistent cached constant {k}')
            output[k] = v
    return output


def install():
    """Reuse official preparation of actions/masks, replacing only preprocess()."""
    from openwam.model.architectures.base import BaseWAMArchitecture
    from openwam.train.openwam_trainer import OpenWAMTrainer
    if getattr(BaseWAMArchitecture,'_dex_cache_installed',False):
        return
    original_prepare = BaseWAMArchitecture.prepare_inputs
    original_preprocess = BaseWAMArchitecture.preprocess
    def preprocess(self, **kwargs):
        pending = self.__dict__.get('_dex_cached_preprocessed')
        if pending is not None:
            return pending
        return original_preprocess(self,**kwargs)
    def prepare(self,batch):
        samples = [batch] if isinstance(batch,dict) else batch
        flags = ['_feature_cache' in s for s in samples]
        if not any(flags):
            return original_prepare(self,batch)
        if not all(flags):
            raise ValueError('Cannot mix online and cached samples')
        self.__dict__['_dex_cached_preprocessed'] = batch_preprocessed(samples,self.device,self.dtype)
        try:
            return original_prepare(self,batch)
        finally:
            self.__dict__.pop('_dex_cached_preprocessed',None)
    original_accelerate = OpenWAMTrainer.prepare_accelerate
    def accelerate(self,*args,**kwargs):
        result = original_accelerate(self,*args,**kwargs)
        if getattr(self.dataset,'feature_cache',None) is not None:
            arch = self.accelerator.unwrap_model(self.architecture)
            # Retain CPU weights for complete official checkpoint serialization.
            for name in ('vae','text_encoder','video_encoder','image_encoder'):
                module = getattr(arch.video_backbone,name,None)
                if isinstance(module,torch.nn.Module):
                    if any(p.requires_grad for p in module.parameters()):
                        raise ValueError(f'Cannot cache a trainable encoder: {name}')
                    module.cpu()
            torch.cuda.empty_cache()
        return result
    BaseWAMArchitecture.preprocess = preprocess
    BaseWAMArchitecture.prepare_inputs = prepare
    OpenWAMTrainer.prepare_accelerate = accelerate
    BaseWAMArchitecture._dex_cache_installed = True
