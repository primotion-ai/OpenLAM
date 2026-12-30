"""Process-local OpenWAM inference adapter for VPP2 public800."""
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from libero_control_io import write
from pro_sampling import POLICY_SEED, VIDEO_SEED

RUNTIME=Path(__file__).resolve().parents[2]/'runtime'
sys.path[:0]=[str(RUNTIME/'third_party'),str(RUNTIME)]
from openwam.deploy import model_loader
from openwam.deploy.engine import JointInferenceEngine
from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
from openwam.model.latent_action.libero_p2 import LiberoP2Inference
from openwam.model.video_backbone.wan.models.text_encoder import HuggingfaceTokenizer
from openwam.model.video_backbone.wan import conditioning
from openwam.deploy.server import main as serve

MODELS = {DualSystemSelfAttnArchitecture: 'baseline', LiberoP2Inference: 'p2'}
_native_load=model_loader.load_from_checkpoint_dir
_native_generate=JointInferenceEngine.generate
_native_args=JointInferenceEngine._filter_architecture_generate_kwargs
_native_video_noise=conditioning.build_deploy_noise

_native_tokenize=HuggingfaceTokenizer.__call__


def load_policy(ckpt_dir, device='cuda', ckpt_name=None):
    """Pin the exact file once, including when the native loader would select the latest step."""
    if ckpt_name is None:
        ckpt_name = Path(model_loader._find_latest_checkpoint(ckpt_dir)).name
    path = Path(ckpt_dir) / ckpt_name
    before = path.stat()
    cfg, architecture = _native_load(ckpt_dir, device=device, ckpt_name=ckpt_name)
    # P2 inherits from the baseline. Only accept the two known concrete architectures.
    model = MODELS.get(type(architecture))
    if model is None:
        raise ValueError(f'Unsupported LIBERO-Pro architecture: {type(architecture).__name__}')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = path.stat()
    if (not os.path.samestat(before, after) or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns):
        raise RuntimeError(f'Checkpoint changed while loading or hashing: {path}')
    # The native server advertises this contract in its WebSocket handshake.
    architecture.repr_contract['libero_pro'] = dict(model=model, weights_sha256=digest)
    print(f'LIBERO-Pro model={model} weights_sha256={digest}', flush=True)
    return cfg, architecture


def tokenize(self,sequence,**kwargs):
    # The native encoder supplies max_length=512 even when seq_len is changed.
    return _native_tokenize(self,sequence,**dict(kwargs,max_length=128))

def generate(self,conditions):
    output=_native_generate(self,dict(conditions,seed=POLICY_SEED,denoise_steps=10,shift=5.,
                shift_video=5.,denoise_mode='sync',num_frames=33,video_num_frames=9,tiled=False))
    if len(output['actions'])!=32:raise ValueError('Expected 32 actions')
    receipt = os.environ.get('PRO_RECEIPT')
    if receipt and not Path(receipt).exists():
        identity = self.architecture.repr_contract['libero_pro']
        write(Path(receipt), dict(**identity, run_id='release', pid=os.getpid(),
              policy_seed=POLICY_SEED, video_seed=VIDEO_SEED, actions=32, denoise_steps=10, shift=5))
    return output

def with_action_noise(self,kwargs):
    if kwargs['seed']!=POLICY_SEED or kwargs['action_num_frames']!=33 or len(kwargs['schedule'])!=11:
        raise ValueError('LIBERO-Pro sampling configuration changed')
    # NativeLASampling forwards initial_action_noise to BaseWAMArchitecture.
    # Use the native unified action width, then the trained action projection.
    noise=torch.randn((1,32,self.architecture.action_dim),dtype=torch.float32,device='cpu',
                      generator=torch.Generator(device='cpu').manual_seed(POLICY_SEED))
    return _native_args(self,dict(kwargs,initial_action_noise=noise))

def video_noise(**kwargs):
    return _native_video_noise(**dict(kwargs,seed=VIDEO_SEED,rand_device='cpu'))

def install():
    model_loader.load_from_checkpoint_dir=load_policy
    JointInferenceEngine.generate=generate
    JointInferenceEngine._filter_architecture_generate_kwargs=with_action_noise
    conditioning.build_deploy_noise=video_noise
    HuggingfaceTokenizer.__call__=tokenize
    random.seed(POLICY_SEED);np.random.seed(POLICY_SEED);torch.manual_seed(POLICY_SEED)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(0.46,0)
    install()
    print(f'OpenWAM LIBERO-Pro: seed {POLICY_SEED}, video seed {VIDEO_SEED}, 32 actions, 10 Euler steps, shift 5',flush=True)
    serve()
