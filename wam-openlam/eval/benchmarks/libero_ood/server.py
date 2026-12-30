"""Process-local OpenWAM P2 inference adapter for VPP2 paper4500."""
from pathlib import Path
import sys
import random
import numpy as np
import torch
RUNTIME=Path(__file__).resolve().parents[2]/'runtime'
sys.path[:0]=[str(RUNTIME/'third_party'),str(RUNTIME)]
from openwam.deploy.engine import JointInferenceEngine
from openwam.model.video_backbone.wan.models.text_encoder import HuggingfaceTokenizer
from openwam.model.video_backbone.wan import conditioning
from openwam.deploy.server import main as serve

_native_generate=JointInferenceEngine.generate
_native_args=JointInferenceEngine._filter_architecture_generate_kwargs
_native_video_noise=conditioning.build_deploy_noise

_native_tokenize=HuggingfaceTokenizer.__call__
def tokenize(self,sequence,**kwargs):
    # The native encoder supplies max_length=512 even when seq_len is changed.
    return _native_tokenize(self,sequence,**dict(kwargs,max_length=128))

def generate(self,conditions):
    output=_native_generate(self,dict(conditions,seed=7,denoise_steps=10,shift=5.,
                shift_video=5.,denoise_mode='sync',num_frames=33,video_num_frames=9,tiled=False))
    if len(output['actions'])!=32:raise ValueError('Expected 32 actions')
    return output

def with_action_noise(self,kwargs):
    if kwargs['seed']!=7 or kwargs['action_num_frames']!=33 or len(kwargs['schedule'])!=11:
        raise ValueError('P2 sampling configuration changed')
    # NativeLASampling forwards initial_action_noise to BaseWAMArchitecture.
    # Use the native unified action width, then the trained action projection.
    noise=torch.randn((1,32,self.architecture.action_dim),dtype=torch.float32,device='cpu',
                      generator=torch.Generator(device='cpu').manual_seed(7))
    return _native_args(self,dict(kwargs,initial_action_noise=noise))

def video_noise(**kwargs):
    return _native_video_noise(**dict(kwargs,seed=8,rand_device='cpu'))

def install():
    JointInferenceEngine.generate=generate
    JointInferenceEngine._filter_architecture_generate_kwargs=with_action_noise
    conditioning.build_deploy_noise=video_noise
    HuggingfaceTokenizer.__call__=tokenize
    random.seed(7);np.random.seed(7);torch.manual_seed(7)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(0.46,0)
    install()
    print('OpenWAM P2 OOD: seed 7, video seed 8, 32 actions, 10 Euler steps, shift 5',flush=True)
    serve()
