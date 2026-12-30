"""VLABench causal P2 policy server."""
import argparse
from contextlib import ExitStack
import functools
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import socket
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

PREP = Path(__file__).resolve().parents[2]
OFFICIAL = PREP/'benchmarks/official'


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt-dir', required=True, type=Path)
    p.add_argument('--ckpt-name', required=True)
    p.add_argument('--gpu', required=True, type=int, choices=range(8))
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--inspect-only', action='store_true')
    p.add_argument('--receipt-dir', type=Path)
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error('Invalid port')
    receipt_dir = a.receipt_dir or Path.cwd()
    receipt_dir.mkdir(parents=True, exist_ok=True)
    sys.path[:0]=[str(Path(__file__).resolve().parent/'training_source'), str(PREP/'runtime'), str(PREP/'runtime/src')]
    cfg = OmegaConf.load(a.ckpt_dir / 'config.yaml')
    training_module=importlib.import_module('model')
    assert training_module.LAYOUT.modality_causal and training_module.LAYOUT.separate_tokens
    objective=training_module.velocity_objective(cfg.la)
    from joint_inference import causal_class
    cls=causal_class(training_module)
    identity = dict(benchmark='vlabench', attention='modality_causal',
                    views=3, LA_tokens=96, action_horizon=32, denoise_steps=10,
                    denoise_mode='sync', execute_steps=32, compile_enabled=True,
                    dit_cache=dict(enabled=True, cosine_threshold=.99, max_skips=3))
    print(json.dumps(identity), flush=True)
    deploy = OmegaConf.load(OFFICIAL / 'configs/deploy.yaml')
    if (int(deploy.inference.denoise_steps) != 10 or
            deploy.inference.denoise_mode != 'sync' or deploy.inference.inference_mode != 'sync' or
            not deploy.optimization.compile.enabled or not deploy.optimization.dit_cache.enabled or
            float(deploy.optimization.dit_cache.cosine_threshold) != .99 or
            int(deploy.optimization.dit_cache.max_skips) != 3):
        raise ValueError('Published deployment recipe changed; review before evaluation')
    deploy.inference.inference_horizon = 32
    if a.inspect_only:
        return
    used = int(subprocess.check_output(['nvidia-smi', '--id='+str(a.gpu),
        '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
    if used >= 100:
        raise RuntimeError('Selected model GPU is occupied; existing jobs are retained')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    import openwam.model as factory
    import openwam.deploy.server as native

    class Server(native.PolicyServer):
        def _pong_payload(self):
            return dict(super()._pong_payload(), vlabench_evaluation=identity)

        def predict(self, obs):
            if any(obs.get('images', {}).get(k) is None for k in
                   ('head_camera', 'left_wrist_camera', 'right_wrist_camera')):
                raise ValueError('All three trained camera slots are required')
            return super().predict(obs)

    def build(name, params):
        if name != 'dual_system_self_attn':
            raise ValueError('Unexpected VLABench architecture')
        model = cls(cfg=params)
        model.attach(cfg.la.expert_dim)
        model.la_objective = objective
        return model

    with ExitStack() as stack:
        stack.enter_context(patch.object(factory, 'build_architecture', build))
        stack.enter_context(patch.object(native, 'PolicyServer', Server))
        server = native.build_server_from_config(deploy, str(a.ckpt_dir.resolve()),
            device='cuda:0', ckpt_name=a.ckpt_name)
    model = server.engine.architecture
    cache = server.engine._dit_cache
    if (not model.joint_compile_enabled or cache is None or cache.cosine_threshold != .99
            or cache.max_consecutive_skips != 3):
        raise RuntimeError('Official compile/cache settings were not installed')
    original = model.generate
    @functools.wraps(original)
    def checked_generate(*args, **kwargs):
        result = original(*args, **kwargs)
        actions = np.asarray(result['actions'])
        if actions.shape != (32, 10) or not np.isfinite(actions).all():
            raise ValueError('Expected finite physical EEF10 actions for all 32 steps')
        sample = model.last_joint_sample
        if sample['la_tokens'] != 96 or sample['steps'] != 10:
            raise RuntimeError('LA sampling did not consume the complete denoising schedule')
        if not getattr(model, '_first_recorded', False):
            write(receipt_dir / 'GPU_FIRST_CHUNK.json',
                  dict(identity, shape=list(actions.shape), sampler=sample))
            model._first_recorded = True
        return result
    model.generate = checked_generate
    write(receipt_dir / 'GPU_MODEL_LOADED.json', identity)
    server.run(host='127.0.0.1', port=a.port)


if __name__ == '__main__':
    main()
