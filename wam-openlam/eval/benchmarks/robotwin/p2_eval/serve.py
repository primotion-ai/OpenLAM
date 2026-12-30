"""Attach the training P2 family before strict checkpoint load; keep native WS API."""
import argparse
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from .io import atomic_json
from .models import construct


def gpu_free(gpu):
    if str(gpu) not in tuple(map(str, range(8))):
        raise ValueError('Select a physical H20 GPU 0..7')
    used = int(subprocess.check_output(['nvidia-smi', '--id=' + str(gpu),
        '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
    if used >= 100:
        raise RuntimeError('GPU{} is occupied ({} MiB); no existing process will be stopped'.format(gpu, used))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bench', choices=('robotwin', 'robocasa'), required=True)
    p.add_argument('--ckpt-dir', type=Path, required=True)
    p.add_argument('--ckpt-name', required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--inspect-only', action='store_true')
    p.add_argument('--receipt', type=Path, required=True)
    a = p.parse_args(argv)
    if not 1024 <= a.port <= 65535:
        p.error('Invalid port')
    saved = OmegaConf.load(a.ckpt_dir / 'config.yaml')
    identity = dict(benchmark=a.bench, checkpoint=str(a.ckpt_dir / a.ckpt_name),
                    cameras=list(saved.la.cameras), la_width=saved.la.expert_dim,
                    attention=saved.la.attention_mode, la_tokens=saved.la.tokens)
    identity.update(denoise_steps=10, denoise_mode='sync', execute_steps=32,
                    dit_cache=dict(enabled=True, cosine_threshold=.99, max_skips=3),
                    compile_enabled=True, gpu=a.gpu, port=a.port)
    atomic_json(a.receipt, dict(identity, status='configured', GPU_loaded=False))
    print(json.dumps(identity, ensure_ascii=False), flush=True)
    if a.inspect_only:
        return
    gpu_free(a.gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    import openwam.model as factory
    import openwam.deploy.server as native
    from openwam.deploy.engine import JointInferenceEngine
    original_server = native.PolicyServer

    class IdentifiedServer(original_server):
        def _pong_payload(self):
            return dict(super()._pong_payload(), p2_evaluation=identity)

        def predict(self, obs):
            images = obs.get('images', {})
            if any(images.get(k) is None for k in ('head_camera', 'left_wrist_camera', 'right_wrist_camera')):
                raise ValueError('All three trained observation views are required; no black-view fallback')
            return super().predict(obs)

    def build(name, params):
        if name != 'dual_system_self_attn':
            raise ValueError('Expected the trained joint-self-attention P2 architecture')
        return construct(params, saved, a.bench)

    # Use the original published deploy configuration, not cfg.inference.steps=20
    # from the training helper. It owns 10 sync steps, cache(.99,3), compile=true.
    deploy = OmegaConf.load(Path(os.environ['P2_OFFICIAL_ROOT']) / 'configs/deploy.yaml')
    deploy.inference.inference_horizon = 32
    with ExitStack() as stack:
        stack.enter_context(patch.object(factory, 'build_architecture', build))
        stack.enter_context(patch.object(native, 'PolicyServer', IdentifiedServer))
        server = native.build_server_from_config(deploy, str(a.ckpt_dir.resolve()),
            device='cuda:0', ckpt_name=a.ckpt_name)
    architecture = server.engine.architecture
    if a.bench == 'robocasa':
        architecture.repr_contract = dict(architecture.repr_contract, representation='robocasa365')
    cache = server.engine._dit_cache
    if (cache is None or cache.cosine_threshold != .99 or cache.max_consecutive_skips != 3
            or not getattr(architecture, 'p2_compile_enabled', False)):
        raise RuntimeError('Published cache/compile settings were not installed; refusing silent fallback')
    if (int(server.cfg.inference.denoise_steps) != 10 or server.cfg.inference.denoise_mode != 'sync'):
        raise RuntimeError('The published synchronous 10-step protocol changed')
    original_generate = architecture.generate

    def checked_generate(*args, **kwargs):
        result = original_generate(*args, **kwargs)
        actions = np.asarray(result['actions'])
        expected = 20 if a.bench == 'robotwin' else 15
        if actions.shape != (32, expected) or not np.isfinite(actions).all():
            raise ValueError('Expected a finite physical 32x{} action chunk'.format(expected))
        if architecture.last_p2_sample['la_tokens'] != 96 or architecture.last_p2_sample['steps'] != 10:
            raise RuntimeError('P2 LA branch was not integrated for all inference steps')
        if not getattr(architecture, '_p2_first_recorded', False):
            atomic_json(a.receipt.with_name(a.receipt.stem + '-first-chunk.json'),
                dict(identity, status='real_P2_chunk_passed', shape=list(actions.shape),
                     sampler=architecture.last_p2_sample))
            architecture._p2_first_recorded = True
        return result

    # Preserve the signature needed by the native engine's generate kwarg filter.
    import functools
    architecture.generate = functools.wraps(original_generate)(checked_generate)
    atomic_json(a.receipt, dict(identity, status='model_loaded', GPU_loaded=True))
    logging.basicConfig(level=logging.INFO)
    server.run(host='127.0.0.1', port=a.port)


if __name__ == '__main__':
    main()
