"""Build the exact OpenWAM TI2V inputs consumed by FeatureCache and PackedWindows."""
import os
from pathlib import Path
import re
from types import SimpleNamespace

import cv2
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from build_frame_cache import build_frames
from cache_decode import EpisodeDecodeDataset
from feature_cache import CHUNK, VERSION, FeatureCache, prompt_key, visual_identity
from openwam.model.video_backbone.wan import encode
from openwam.model.video_backbone.wan.models.text_encoder import HuggingfaceTokenizer, WanTextEncoder
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38
from openwam.model.video_backbone.wan.variants.ti2v import TI2VVariant
from stage_io import digest, read, write

CONSTANTS = dict(height=384, width=320, num_frames=9, vace_context=None,
                 fuse_vae_embedding_in_latents=True, num_clean_prefix_frames=0,
                 clip_feature=None, y=None)
DTYPE = torch.bfloat16


def foundation():
    root = Path(os.environ['OPENWAM_FOUNDATION'])
    weights = [(int(m[1]), p) for p in root.glob('checkpoint_step_*.safetensors')
               if (m := re.fullmatch(r'checkpoint_step_(\d+)\.safetensors', p.name))]
    if not weights or not (root / 'config.yaml').is_file():
        raise FileNotFoundError(f'Missing OpenWAM Foundation checkpoint or config under {root}')
    return max(weights)[1]


def load_frozen(weights, kind, device):
    # The VAE also has ordinary CPU tensors for its latent mean and scale.
    if kind == 'vae':
        model = WanVideoVAE38()
    else:
        with torch.device('meta'):
            model = WanTextEncoder()
    prefix = f'video_backbone.{kind}.'
    with safe_open(weights, framework='pt', device='cpu') as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        model.load_state_dict(state, strict=True, assign=True)
    return model.to(device=device, dtype=DTYPE).eval().requires_grad_(False)


def save(path, values):
    tmp = path.with_suffix('.partial')
    save_file({k: x.cpu().contiguous() for k, x in values.items()}, str(tmp))
    tmp.replace(path)


@torch.inference_mode()
def encode_prompts(model, tokenizer, prompts, device):
    context, lengths = encode.encode_text(prompts, tokenizer=tokenizer, text_encoder=model, device=device)
    if (context.shape != (len(prompts), 512, 4096) or lengths.shape != (len(prompts),)
            or not torch.isfinite(context).all() or not (lengths > 0).all()):
        raise ValueError('Invalid umT5 features')
    return context, lengths


def text_cache(out, prompts, weights, device):
    missing = [p for p in prompts if not (out / 'text' / (prompt_key(p) + '.safetensors')).is_file()]
    if not missing:
        return
    tokenizer = HuggingfaceTokenizer(name=str(weights.parent / 'tokenizer/google/umt5-xxl'),
                                     seq_len=512, clean='whitespace', local_files_only=True)
    model = load_frozen(weights, 'text_encoder', device)
    for start in range(0, len(missing), 16):
        batch = missing[start:start + 16]
        context, lengths = encode_prompts(model, tokenizer, batch, device)
        for i, prompt in enumerate(batch):
            save(out / 'text' / (prompt_key(prompt) + '.safetensors'),
                 dict(context=context[i:i+1], seq_lens=lengths[i:i+1]))
    print('Encoded prompts', len(missing), flush=True)


@torch.inference_mode()
def encode_windows(vae, samples, device):
    pixels = torch.cat([encode.preprocess_video(x['video'], dtype=DTYPE, device=device)
                        for x in samples], dim=0)
    latents = encode.encode_video(pixels, vae=vae).to(dtype=DTYPE, device=device)
    if latents.shape != (len(samples), 48, 3, 24, 20) or not torch.isfinite(latents).all():
        raise ValueError(f'Invalid video features: {latents.shape}')
    cond = TI2VVariant().build_train_conditioning(
        None, input_latents=latents, ref_images=[x['first_frame_image'] for x in samples])
    return dict(input_latents=latents.cpu(), first_frame_latents=cond['first_frame_latents'].cpu())


def video_path(out, index):
    return out / 'video' / f'{index:06d}.safetensors'


def verify_video(path, count):
    with safe_open(path, framework='pt', device='cpu') as f:
        for key, frames in (('input_latents', 3), ('first_frame_latents', 1)):
            tensor = f.get_slice(key)
            if tensor.get_shape() != [count, 48, frames, 24, 20] or tensor.get_dtype() != 'BF16':
                raise ValueError(f'Invalid {key} in {path}')


def verify_text(out, prompts):
    for prompt in prompts:
        path = out / 'text' / (prompt_key(prompt) + '.safetensors')
        with safe_open(path, framework='pt', device='cpu') as f:
            if f.get_slice('context').get_shape() != [1, 512, 4096] or f.get_slice('seq_lens').get_shape() != [1]:
                raise ValueError(f'Invalid prompt features: {path}')


def metadata(reader, weights):
    base = Path(os.environ['OPENWAM_MAIN'])
    files = ['openwam/dataloader/transforms/multiview.py', 'openwam/model/video_backbone/wan/encode.py',
             'openwam/model/video_backbone/wan/variants/ti2v.py']
    hashes = {'reference/OpenWAM/' + path: digest(base / path) for path in files}
    for name in ('dataset_native80.py', 'cache_decode.py'):
        hashes['scripts/' + name] = digest(Path(__file__).with_name(name))
    return dict(version=VERSION, visual_identity=visual_identity(reader), source_hashes=hashes,
                windows=len(reader), shards=(len(reader) + CHUNK - 1) // CHUNK, chunk=CHUNK,
                constants=CONSTANTS, foundation=weights.name, foundation_bytes=weights.stat().st_size,
                encoding='wan22_ti2v_5b_bf16_umt5_512_v1')


def completion(meta):
    return dict(passed=True, windows=meta['windows'], shards=meta['shards'],
                visual_identity=meta['visual_identity'])


def check_existing(reader, out, meta, prompts):
    path = out / 'manifest.json'
    if not path.exists():
        if out.exists() and any(out.iterdir()):
            raise ValueError(f'Refusing to replace unrecognized features: {out}')
        return False
    existing = FeatureCache(out, reader, require_complete=False).manifest
    complete = out / 'COMPLETE.json'
    if complete.exists():
        required = ['version', 'windows', 'shards', 'chunk', 'constants']
        if 'foundation' in existing:
            required += ['foundation', 'foundation_bytes', 'encoding']
        if read(complete) != completion(meta) or any(existing.get(k) != meta[k] for k in required):
            raise ValueError(f'Incompatible completed features: {out}')
        verify_text(out, prompts)
        return True
    if existing != meta:
        raise ValueError(f'Incompatible partial features, choose a new DEXJOCO_FEATURE_CACHE: {out}')
    return False


def start(out, meta, prompts, weights, device):
    if not torch.cuda.is_available():
        raise RuntimeError('New VAE and text features require CUDA')
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'manifest.json').exists():
        write(out / 'manifest.json', meta)
    for folder in ('text', 'video', 'progress'):
        (out / folder).mkdir(exist_ok=True)
    text_cache(out, prompts, weights, device)
    verify_text(out, prompts)
    torch.cuda.empty_cache()


def video_cache(reader, group, out, meta, weights, batch, complete):
    cv2.setNumThreads(1)
    dataset = EpisodeDecodeDataset(SimpleNamespace(reader=reader))
    vae = None
    # Adjacent shards on a rank reuse the same decoded episode.
    first = meta['shards'] * group.rank // group.size
    last = meta['shards'] * (group.rank + 1) // group.size
    for index in range(first, last):
        lo, hi = index * CHUNK, min((index + 1) * CHUNK, len(reader))
        path = video_path(out, index)
        receipt = out / 'progress' / f'{index:06d}.json'
        if complete:
            verify_video(path, hi - lo)
            continue
        info = dict(shard=index, start=lo, end=hi, visual_identity=meta['visual_identity'],
                    source_hashes=meta['source_hashes'])
        if receipt.exists():
            if read(receipt) != dict(info, sha256=digest(path)):
                raise ValueError(f'Invalid cached video shard: {path}')
            verify_video(path, hi - lo)
            continue
        if vae is None:
            vae = load_frozen(weights, 'vae', group.device)
        chunks = []
        for offset in range(lo, hi, batch):
            samples = [dataset[i] for i in range(offset, min(offset + batch, hi))]
            chunks.append(encode_windows(vae, samples, group.device))
        save(path, {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]})
        verify_video(path, hi - lo)
        write(receipt, dict(info, sha256=digest(path)))
        if (index - first) % 20 == 0 or index == last - 1:
            print(f'Video rank={group.rank} shard={index} local={index - first + 1}/{last - first}', flush=True)


def cache(reader, group):
    out = Path(os.environ['DEXJOCO_FEATURE_CACHE'])
    weights = foundation()
    batch = int(os.getenv('DEXJOCO_CACHE_BATCH', '16'))
    if not 1 <= batch <= CHUNK:
        raise ValueError(f'DEXJOCO_CACHE_BATCH must be in 1..{CHUNK}')
    meta = metadata(reader, weights)
    prompts = sorted({row['prompt'] for row in reader.rows})
    group.once(build_frames, reader)
    complete = group.once(check_existing, reader, out, meta, prompts)
    if complete:
        video_cache(reader, group, out, meta, weights, batch, True)
        group.wait()
        if group.rank == 0:
            print('Reusing verified feature cache', out)
        return
    with group.writer(out):
        group.once(start, out, meta, prompts, weights, group.device)
        video_cache(reader, group, out, meta, weights, batch, False)
        group.wait()
        group.once(write, out / 'COMPLETE.json', completion(meta))
        if group.rank == 0:
            print('Published', meta['windows'], 'video windows and', len(prompts), 'prompts', flush=True)
