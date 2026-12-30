"""Install the FAAS82 action decoder before native state-dict loading."""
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
    original_init = Arch.__init__

    def initialize(self,cfg=None):
        original_init(self,cfg)
        if cfg is not None and int(cfg.get('action_dim',80)) == 82:
            dim = self.action_backbone.action_decoder.in_features
            self.action_backbone.action_decoder = nn.Sequential(nn.Linear(dim,dim),nn.SiLU(),AlignedOutput(dim))

    Arch.__init__ = initialize
    Arch._faas82_installed = True
