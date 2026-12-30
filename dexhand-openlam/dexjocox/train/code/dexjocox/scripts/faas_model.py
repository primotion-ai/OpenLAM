"""Project-local FAAS82 architecture extension; also required by deployment.

Keep the pretrained DiT. Reinitialize action input, proprio input and the new
two-layer output MLP. Strict loading remains mandatory for all other tensors.
"""
import json
from pathlib import Path
import torch
from torch import nn


class AlignedOutput(nn.Linear):
    """Keep ZeRO-flattened BF16 parameters 16-byte aligned, expose only 82 outputs.

    An 82-element bias shifts following parameters off the 8-element BF16
    boundary. Compiled kernels may assume 16-byte alignment. Six internal
    padding rows are not action slots and never enter the loss or decoder.
    """
    def __init__(self,dim):
        super().__init__(dim,88)

    def forward(self,x):
        return super().forward(x)[...,:82].contiguous()


def install():
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture as Arch
    if getattr(Arch,'_faas82_installed',False):
        return
    original_init, original_load = Arch.__init__, Arch.load_checkpoint

    def initialize(self,cfg=None):
        original_init(self,cfg)
        if cfg is not None and int(cfg.get('action_dim',80)) == 82:
            dim = self.action_backbone.action_decoder.in_features
            self.action_backbone.action_decoder = nn.Sequential(nn.Linear(dim,dim),nn.SiLU(),AlignedOutput(dim))

    def load(self,path,strict=True):
        if not isinstance(self.action_backbone.action_decoder,nn.Sequential):
            return original_load(self,path,strict)
        from safetensors import safe_open
        with safe_open(path,framework='pt') as f:
            keys = set(f.keys())
            if any(k.startswith('la_backbone.') for k in keys) and not hasattr(self, 'la_backbone'):
                import sys
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'la_v5_50k/scripts'))
                from la_inference import LAInferencePolicy
                self.__class__ = LAInferencePolicy
                self.attach_la(0.1)
            # A trained FAAS82 checkpoint must use fully strict ordinary loading.
            if 'action_backbone.action_decoder.2.weight' in keys:
                return original_load(self,path,strict)
            if f.get_slice('action_backbone.action_encoder.weight').get_shape()[1] != 80:
                raise ValueError('FAAS warm-start requires the 80D foundation checkpoint')
        from safetensors.torch import load_file
        state = load_file(path)
        reset_prefixes = ('action_backbone.action_encoder.','action_backbone.action_decoder.','proprio_encoder.')
        target = self.state_dict()
        removed = {k for k in state if k.startswith(reset_prefixes)}
        expected_old = {p+s for p in reset_prefixes for s in ('weight','bias')}
        if removed != expected_old:
            raise ValueError(f'Unexpected foundation projections: {removed}')
        for k in removed:
            del state[k]
        missing_expected = {k for k in target if k.startswith(reset_prefixes)}
        for k,v in state.items():
            if k not in target or v.shape != target[k].shape:
                raise ValueError(f'Unexpected backbone mismatch: {k}')
        missing,unexpected = self.load_state_dict(state,strict=False,assign=any(p.is_meta for p in self.parameters()))
        if set(missing)!=missing_expected or unexpected:
            raise ValueError(f'Unexpected missing/unexpected keys: {missing}, {unexpected}')
        if any(p.is_meta for p in self.parameters()):
            raise ValueError('Unmaterialized parameters after FAAS warm-start')
        report = dict(source=str(path),reset=sorted(missing),loaded_tensors=len(state),passed=True)
        print('FAAS82 warm-start '+json.dumps(report),flush=True)

    Arch.__init__,Arch.load_checkpoint = initialize,load
    Arch._faas82_installed = True
