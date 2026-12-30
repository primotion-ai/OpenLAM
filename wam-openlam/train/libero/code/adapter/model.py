"""LIBERO geometry. The inherited forward owns all 30 MoT layers."""
import torch
from openwam.model.action_backbone.separate_action_dit import ActionDiT
from openwam.model.architectures.video_la_action import VideoLAAction
from lam_scaling.downstream.openwam.objectives.flow_matching import raw_stream_loss


class LiberoLA(VideoLAAction):
    def attach(self, expert_dim):
        video, action = self.video_backbone, self.action_backbone
        if (video.dim, action.dim, action.action_dim, action.num_layers, action.num_heads, action.head_dim) != (3072, 1024, 80, 30, 24, 128):
            raise ValueError("Unexpected foundation geometry for LIBERO")
        self.la_shape = (32, 14336)
        self.la_representation = "native_frame_linear"
        self.independent_times = True
        self.attention_preset = "mutual"
        self.la_pair_gap = 1
        ref = next(action.parameters())
        with torch.device(ref.device):
            branch = ActionDiT(action_dim=14336, dim=expert_dim, ffn_dim=4 * expert_dim,
                               num_heads=24, num_layers=30, video_dim=3072,
                               bridge_layers=action.bridge_layers, variant=action.variant,
                               attn_head_dim=128, text_dim=action.text_dim,
                               freq_dim=action.freq_dim, max_action_len=32,
                               shift_action=action.shift_action)
        self.la_backbone = branch.to(dtype=ref.dtype)

    def compute_loss(self, *, la_targets, la_valid, **kwargs):
        if la_targets.shape[1:] != self.la_shape or la_valid.shape != (*la_targets.shape[:2], 1):
            raise ValueError("Expected LIBERO LA [B,32,14336] and validity [B,32,1]")
        return raw_stream_loss(self, la_targets=la_targets, la_valid=la_valid, **kwargs)
