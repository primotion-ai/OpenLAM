"""Validate the DexJoCo-X data/model contract, independent of the experiment budget."""
import json
import math
from pathlib import Path
from omegaconf import OmegaConf


def positive_int(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}, got {value!r}')


def finite(name, value, *, minimum=0, maximum=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'Invalid {name}={value!r}, expected a finite value in [{minimum}, {maximum}]')


def derive_fields(cfg):
    """Resolve model-dependent defaults while leaving explicit dimensions subject to validation."""
    la = cfg.la
    positive_int('la.hidden_dim', la.hidden_dim)
    if la.implementation == 'auto':
        la.implementation = f'native14b_per_view{la.hidden_dim}_linear'
    if la.ffn_dim == 'auto':
        la.ffn_dim = 4 * la.hidden_dim
    if cfg.model.architecture.attention_mask_mode == 'auto':
        cfg.model.architecture.attention_mask_mode = 'mutual' if la.attention_mode == 'full_mutual' else 'action_sees_video'
    if cfg.project.seed is not None:
        cfg.dataloader.seed = cfg.project.seed
    if OmegaConf.select(cfg, 'project.wandb.run_name') == 'auto':
        d, t = cfg.downstream, cfg.training
        for name, value in [('nodes', d.nodes), ('gpus', d.gpus), ('batch_size', t.batch_size),
                            ('gradient_accumulation_steps', t.gradient_accumulation_steps)]:
            positive_int(name, value)
        finite('la.loss_weight', la.loss_weight)
        world = d.nodes * d.gpus
        batch = world * t.batch_size * t.gradient_accumulation_steps
        steps = t.max_steps
        duration = f'{t.num_epochs}ep' if steps is None else f'{steps}steps'
        if type(steps) is int and steps % 1000 == 0:
            duration = f'{steps // 1000}k'
        cfg.project.wandb.run_name = (
            f'dexjoco-ablation-{d.ablation_id}-perview{la.hidden_dim}-{la.attention_mode}'
            f'-la{la.loss_weight:g}-{world}gpu-bs{batch}-{duration}')
    return cfg


def validate_ablation_config(cfg):
    t, la, d = cfg.training, cfg.la, cfg.downstream
    # These fields describe the reader, teacher, cached video and joint attention geometry.
    expected = {
        'downstream.benchmark': 'dexjocox',
        'la.token_layout': 'per_view', 'la.noise_space_dim': 21504,
        'la.normalization': 'train_moments_v1',
        'model.architecture.video_attention_mask_mode': 'first_frame_causal',
        'model.architecture.variant': 'joint_self_attn',
        'model.video_backbone.name': 'wan22_ti2v_5b',
        'model.video_backbone.components.0.extra_kwargs.dim': 3072,
        'model.video_backbone.components.0.extra_kwargs.num_heads': 24,
        'model.video_backbone.components.0.extra_kwargs.num_layers': 30,
        'model.video_backbone.components.0.extra_kwargs.in_dim': 48,
        'model.video_backbone.components.0.extra_kwargs.out_dim': 48,
        'model.action_backbone.dim': 1024, 'model.action_backbone.ffn_dim': 4096,
        'dataloader.window_stride': 1, 'dataloader.split': 'train', 'dataloader.multiview': True,
    }
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual != value:
            raise ValueError(f'Incompatible {key}={actual!r}, expected {value!r}')
    for key in ('nodes', 'gpus'):
        positive_int(f'downstream.{key}', d[key])
    for key in ('batch_size', 'gradient_accumulation_steps'):
        positive_int(f'training.{key}', t[key])
    for key in ('max_steps', 'num_epochs'):
        if t[key] is not None:
            positive_int(f'training.{key}', t[key])
    if t.max_steps is None and t.num_epochs is None:
        raise ValueError('Set training.max_steps or training.num_epochs')
    for key in ('save_steps', 'keep_last_k_ckpts', 'dataset_num_workers', 'gradient_checkpointing_layers'):
        if key not in ('save_steps', 'gradient_checkpointing_layers') or t[key] is not None:
            positive_int(f'training.{key}', t[key], 0)
    for epoch in t.save_at_epoch_ends:
        positive_int('training.save_at_epoch_ends', epoch)
    if t.use_gradient_checkpointing_offload:
        raise ValueError('The current LA forward does not implement activation offload')
    if t.gradient_checkpointing_layers is not None and t.gradient_checkpointing_layers > 30:
        raise ValueError('Gradient checkpointing exceeds the 30 DiT layers')
    for key in ('learning_rate', 'weight_decay', 'lambda_video', 'lambda_action'):
        finite(f'training.{key}', t[key])
    if not (la.loss_weight or t.lambda_video or t.lambda_action):
        raise ValueError('At least one training loss must have a positive weight')
    for key in ('action_lr', 'video_lr', 'max_grad_norm'):
        if t[key] is not None:
            finite(f'training.{key}', t[key])
    for key in ('warmup_ratio', 'lr_min_ratio'):
        finite(f'training.{key}', t[key], maximum=1)
    if not OmegaConf.is_list(t.adam_betas) or len(t.adam_betas) != 2:
        raise ValueError('Expected two AdamW betas')
    for beta in t.adam_betas:
        finite('training.adam_betas', beta, maximum=math.nextafter(1., 0.))
    if t.lr_scheduler not in ('cosine', 'constant', None):
        raise ValueError('This trainer supports cosine or constant learning rates')
    if type(t.zero_stage) is not int or t.zero_stage not in (0, 1, 2, 3) or t.mixed_precision not in ('no', 'fp16', 'bf16'):
        raise ValueError('Invalid DeepSpeed stage or mixed precision')
    if cfg.project.seed is not None and type(cfg.project.seed) is not int:
        raise ValueError('project.seed must be an integer or null')

    world = d.nodes * d.gpus
    batch = world * t.batch_size * t.gradient_accumulation_steps
    # A dry run can precede --prepare-data. Avoid inventing an epoch size in that case.
    manifest = Path(cfg.dataloader.dataset_dir) / 'episodes.json'
    steps = 20 if t.debug else t.max_steps
    presentations = None
    if manifest.is_file():
        windows = sum(r['steps'] for r in json.loads(manifest.read_text()) if r['split'] == 'train')
        positive_int('training window count', windows)
        # Accelerate synchronizes a partial accumulation at the end of each epoch.
        per_rank = math.ceil(windows / (world * t.batch_size))
        per_epoch = math.ceil(per_rank / t.gradient_accumulation_steps)
        if t.num_epochs is not None:
            steps = min(steps or math.inf, per_epoch * t.num_epochs)
        full, tail = divmod(steps, per_epoch)
        presentations = (full * per_rank + tail * t.gradient_accumulation_steps) * world * t.batch_size
    elif t.gradient_accumulation_steps == 1 and t.num_epochs is None:
        presentations = steps * batch
    return dict(experiment=d.ablation_id, width=la.hidden_dim, attention=la.attention_mode,
                la_loss_weight=la.loss_weight, video_loss_weight=t.lambda_video, action_loss_weight=t.lambda_action,
                nodes=d.nodes, gpus_per_node=d.gpus, world_size=world, batch_per_gpu=t.batch_size,
                gradient_accumulation_steps=t.gradient_accumulation_steps, global_batch_size=batch,
                learning_rate=t.learning_rate, optimizer_steps=steps, save_steps=10 if t.debug else t.save_steps,
                sample_presentations=presentations)
