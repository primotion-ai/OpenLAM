"""Load a compatible OpenLAM encoder for offline DexJoCo-X labeling."""
import re

import torch
from torch import nn
import torch.distributed.checkpoint as dcp

from openlam.checkpoint import verify_checkpoint
from openlam.models.config import TIERS, ModelConfig
from openlam_blocks import Transformer, patchify
from stage_io import digest, read, write

# Source revision of the bundled encoder implementation.
REVISION = '677ee588d0de86f20b2ae21b2e765493c49b634f'


class Encoder(nn.Module):
    """Native V5 encoder and posterior mean. Keep the DCP state names unchanged."""
    def __init__(self, tier):
        super().__init__()
        width, heads, depth = TIERS[tier]
        self.backbone = nn.Module()
        self.backbone.action_latent = nn.Parameter(torch.empty(1, 1, 7, 588))
        self.backbone.encoder = Transformer(588, width, 1024, depth, heads, 263, temporal=True)
        self.backbone.to_mean = nn.Linear(width, 1024)

    @torch.inference_mode()
    def forward(self, rgb):
        patches = patchify(rgb, 14)
        action = self.backbone.action_latent.expand(len(rgb), 2, -1, -1)
        with torch.autocast(rgb.device.type, enabled=rgb.is_cuda, dtype=torch.bfloat16):
            features = self.backbone.encoder(torch.cat([action, patches], dim=2))
            return self.backbone.to_mean(features[:, 1:, :7]).squeeze(1).float()


def _is_export(ckpt):
    return (ckpt / 'config.json').is_file() and not (ckpt / '_SUCCESS').is_file()


def teacher_info(ckpt):
    """Use the original training manifest to identify the same teacher across formats."""
    if _is_export(ckpt):
        from openlam.label import teacher_identity

        # Check the export inventory and the metadata used for cache selection.
        identity = teacher_identity(ckpt)
        for line in (ckpt / 'SHA256SUMS').read_text().splitlines():
            checksum, name = line.split('  ', 1)
            if name in ('config.json', 'model.safetensors.index.json') and digest(ckpt / name) != checksum:
                raise ValueError(f'Checksum mismatch: {name}')
        config = read(ckpt / 'config.json')
        source = config.get('source_manifest_sha256')
        if not isinstance(source, str) or not re.fullmatch('[0-9a-f]{64}', source):
            raise ValueError(f'Missing or invalid source_manifest_sha256: {ckpt}')
        if config.get('component') not in (None, 'encoder') or config.get('dtype') != 'float32':
            raise ValueError(f'Expected a full or encoder-only FP32 OpenLAM export: {ckpt}')
        tier, step = identity['tier'], identity['step']
        model = config['model']
    else:
        if not (ckpt / '_SUCCESS').is_file():
            raise ValueError(f'Expected a completed OpenLAM DCP checkpoint or Safetensors export: {ckpt}')
        meta = read(ckpt / 'metadata.json')
        tier, step = meta['contract']['tier'], meta['total_step']
        model = meta['contract'].get('model')
        source = digest(ckpt / 'files.json')
    if tier not in TIERS or type(step) is not int or step < 0:
        raise ValueError(f'Invalid OpenLAM model or training step: {ckpt}')
    spec = ModelConfig(*TIERS[tier])
    if model is not None and any(model.get(k) != v for k, v in vars(spec).items()):
        raise ValueError(f'Incompatible OpenLAM model dimensions: {ckpt}')
    return dict(tier=tier, step=step, sha256=source)


def export(ckpt, out, teacher):
    """Build the same BF16 encoder/mean cache on rank zero for either input format."""
    if teacher_info(ckpt) != teacher:
        raise ValueError('Checkpoint does not match the selected teacher')
    if _is_export(ckpt):
        from openlam.inference import load_model, verify

        verify(ckpt)
    else:
        verify_checkpoint(ckpt, teacher['sha256'])
    path = out / 'encoder_bf16.pt'
    receipt = path.with_suffix('.json')
    if path.exists() and receipt.exists() and read(receipt) == dict(teacher=teacher, sha256=digest(path)):
        return
    with torch.device('meta'):
        encoder = Encoder(teacher['tier'])
    print('Loading OpenLAM', teacher['tier'], 'step', teacher['step'], 'from', ckpt, flush=True)
    if _is_export(ckpt):
        # The shared loader validates all keys and shapes. DexJoCo-X only uses the mean.
        state = load_model(ckpt, encoder_only=True).state_dict()
        encoder.load_state_dict({k: state[k] for k in encoder.state_dict()}, strict=True, assign=True)
        del state
    else:
        encoder.to_empty(device='cpu')
        dcp.load({'model': encoder.state_dict()}, checkpoint_id=ckpt / 'shards', no_dist=True)
    tmp = path.with_suffix('.partial')
    torch.save(encoder.bfloat16().state_dict(), tmp)
    tmp.replace(path)
    write(receipt, dict(teacher=teacher, sha256=digest(path)))


def load_encoder(out, device):
    teacher = read(out / 'manifest.json')['teacher']
    if read(out / 'encoder_bf16.json')['teacher'] != teacher:
        raise ValueError('Cached encoder and labels use different teachers')
    with torch.device('meta'):
        encoder = Encoder(teacher['tier'])
    state = torch.load(out / 'encoder_bf16.pt', mmap=True, map_location='cpu', weights_only=True)
    encoder.load_state_dict(state, strict=True, assign=True)
    # The analytic positional buffer is nonpersistent. Rebuild in FP32 before conversion.
    pos = encoder.backbone.encoder.pos_enc
    pos.to_empty(device='cpu')
    pos.reset_parameters()
    dtype = torch.bfloat16 if torch.device(device).type == 'cuda' else torch.float32
    return encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)
