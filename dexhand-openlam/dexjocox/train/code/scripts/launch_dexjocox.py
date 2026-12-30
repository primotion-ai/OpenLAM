"""Resolve one DexJoCo-X configuration for preview, validation and all torchrun workers."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

CODE = Path(__file__).resolve().parents[1]
TRAIN = CODE / 'benchmarks/dexjocox/la4096'
OFFLINE = CODE / 'dexjocox/scripts'
sys.path.insert(0, str(TRAIN))
from ablation_config import derive_fields, positive_int
from check_dexjocox_ablation import check_inputs, check_gpu
from check_resume_preset import check_resume
from policy_config import validate_policy_config
from topology import platform_environment

FLAGS = {
    'batch-size': 'training.batch_size',
    'gradient-accumulation-steps': 'training.gradient_accumulation_steps',
    'max-steps': 'training.max_steps', 'num-epochs': 'training.num_epochs',
    'save-steps': 'training.save_steps', 'learning-rate': 'training.learning_rate',
    'weight-decay': 'training.weight_decay', 'warmup-ratio': 'training.warmup_ratio',
    'lr-scheduler': 'training.lr_scheduler', 'max-grad-norm': 'training.max_grad_norm',
    'video-loss-weight': 'training.lambda_video', 'action-loss-weight': 'training.lambda_action',
    'la-loss-weight': 'la.loss_weight', 'la-hidden-dim': 'la.hidden_dim',
    'attention-mode': 'la.attention_mode', 'seed': 'project.seed',
    'nodes': 'downstream.nodes', 'gpus-per-node': 'downstream.gpus',
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for stage in ('prepare-data', 'label', 'cache', 'train-only', 'all', 'inspect', 'check'):
        modes.add_argument('--' + stage, dest='stage', action='store_const', const=stage)
    parser.set_defaults(stage='train-only')
    parser.add_argument('--dry-run', action='store_true', help='Preview commands without launching workers')
    parser.add_argument('--config', type=Path, help='YAML patch or complete Hydra experiment YAML')
    parser.add_argument('--resume', type=Path, help='Resume matching SFT optimizer state')
    parser.add_argument('--num-gpus', type=int, help='Total GPU workers, all nodes combined')
    for flag, key in FLAGS.items():
        parser.add_argument('--' + flag, metavar='VALUE', help=key)
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('overrides', nargs='*', metavar='KEY=VALUE')
    args = parser.parse_intermixed_args()
    if args.resume and args.stage != 'train-only':
        parser.error('--resume requires --train-only')
    if args.stage in ('inspect', 'check') and args.dry_run:
        parser.error('Use --inspect, --check or --dry-run separately')
    return args


def apply_patch(cfg, patch):
    if not isinstance(patch, DictConfig):
        raise ValueError('Expected a YAML mapping')
    # An epoch-only or step-only override replaces the other inherited limit.
    train = patch.get('training', {})
    if 'training' in patch and not isinstance(train, DictConfig):
        raise ValueError('training must be a mapping')
    if 'num_epochs' in train and 'max_steps' not in train and train.num_epochs is not None:
        cfg.training.max_steps = None
    if 'max_steps' in train and 'num_epochs' not in train and train.max_steps is not None:
        cfg.training.num_epochs = None
    return OmegaConf.merge(cfg, patch)


def resolve(args):
    base = Path(os.environ['DEXJOCO_CONFIG_DIR']) / 'config.yaml'
    patch = None
    if args.config:
        patch = OmegaConf.load(args.config)
        if not isinstance(patch, DictConfig):
            raise ValueError('Expected a YAML mapping')
        if 'defaults' in patch:
            base, patch = args.config.resolve(), None
    with initialize_config_dir(config_dir=str(base.parent.resolve()), version_base=None):
        cfg = compose(config_name=base.name)
    OmegaConf.set_struct(cfg, True)
    if patch is not None:
        cfg = apply_patch(cfg, patch)
    params = args.set + args.overrides
    for item in params:
        if '=' not in item or '.' not in item.split('=', 1)[0]:
            raise ValueError(f'Expected a dotted override such as training.batch_size=8, got {item!r}')
    for name, key in FLAGS.items():
        value = getattr(args, name.replace('-', '_'))
        if value is not None:
            params.append(f'{key}={value}')
    keys = [x.split('=', 1)[0] for x in params]
    if len(set(keys)) != len(keys):
        raise ValueError('Specify each command-line field only once')
    cfg = apply_patch(cfg, OmegaConf.from_dotlist(params))
    d = cfg.downstream
    if args.num_gpus is not None:
        total = args.num_gpus
        positive_int('--num-gpus', total)
        if 'downstream.nodes' in keys:
            positive_int('--nodes', d.nodes)
            if total % d.nodes or ('downstream.gpus' in keys and d.nodes * d.gpus != total):
                raise ValueError('Total GPU count must equal nodes times GPUs per node')
            d.gpus = total // d.nodes
        else:
            if 'downstream.gpus' not in keys:
                d.gpus = min(total, d.gpus)
            positive_int('--gpus-per-node', d.gpus)
            if total % d.gpus:
                raise ValueError('Specify a homogeneous layout with --nodes or --gpus-per-node')
            d.nodes = total // d.gpus
    if d.get('ablation_id') is None:
        raise ValueError('The experiment configuration must identify a DexJoCo-X preset')
    OmegaConf.resolve(cfg)
    derive_fields(cfg)
    summary = validate_policy_config(cfg)
    if args.resume:
        cfg.training.resume_ckpt_path = str(args.resume.resolve())
        cfg.training.finetune_ckpt_path = None
    if cfg.training.resume_ckpt_path:
        if not cfg.training.use_seedable_sampler or cfg.project.seed is None:
            raise ValueError('Reproducible resume requires a project seed and a seedable sampler')
        if cfg.training.finetune_ckpt_path:
            raise ValueError('Choose resume or Foundation initialization, or use --resume DIR')
        check_resume(Path(cfg.training.resume_ckpt_path), cfg)
    elif not cfg.training.finetune_ckpt_path:
        raise ValueError('Missing Foundation initialization')
    for location in (cfg.training.output_path, cfg.dataloader.dataset_dir,
                     cfg.training.finetune_ckpt_path, cfg.training.resume_ckpt_path):
        if location is not None and not Path(location).is_absolute():
            raise ValueError(f'Use absolute paths across worker processes: {location}')
    if cfg.training.finetune_ckpt_path:
        os.environ['OPENWAM_FOUNDATION'] = str(cfg.training.finetune_ckpt_path)
    os.environ['DEXJOCO_PREPARED_ROOT'] = str(cfg.dataloader.dataset_dir)
    return cfg, summary


def topology(nodes, gpus, dry):
    positive_int('nodes', nodes)
    positive_int('gpus per node', gpus)
    env = os.environ.copy()
    if dry or nodes == 1:
        if nodes == 1 and env.get('RANK', '0') == '0' and not env.get('PET_NODE_RANK'):
            env.setdefault('NODE_RANK', '0')
        if not any(env.get(k) for k in ('NODE_RANK', 'PET_NODE_RANK', 'GROUP_RANK', 'RANK')):
            env['NODE_RANK'] = '0'
        env.setdefault('MASTER_ADDR', env.get('PET_MASTER_ADDR', 'train-master' if nodes > 1 else '127.0.0.1'))
        env.setdefault('MASTER_PORT', env.get('PET_MASTER_PORT', '29500'))
    values = platform_environment(env, nodes, gpus)
    os.environ.update(values)
    rank = values['NODE_RANK']
    launch = [sys.executable, '-m', 'torch.distributed.run', f'--nnodes={nodes}', f'--nproc-per-node={gpus}']
    if nodes == 1:
        launch += ['--standalone', '--local-addr=127.0.0.1']
    else:
        launch += [f'--node-rank={rank}', '--master-addr=' + values['MASTER_ADDR'],
                   '--master-port=' + values['MASTER_PORT']]
    return rank, launch + ['--max-restarts=0']


def offline_layout():
    env = os.environ
    nodes = int(env.get('DEXJOCO_NODES') or env.get('NNODES') or env.get('PET_NNODES') or 1)
    gpus = env.get('DEXJOCO_GPUS_PER_NODE') or env.get('NPROC_PER_NODE') or env.get('PET_NPROC_PER_NODE')
    if not gpus or gpus.lower() in ('auto', 'gpu'):
        gpus = 1 if nodes == 1 else 8
    return nodes, int(gpus)


def run(command, dry):
    print('command:', shlex.join(map(str, command)), flush=True)
    if not dry:
        subprocess.run(command, check=True)


def save_config(cfg, path):
    """Materialize the exact preflight input for Hydra on this node."""
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    snapshot.hydra = {'run': {'dir': str(path.parent.parent / 'hydra')}, 'job': {'chdir': False}}
    tmp = path.with_suffix('.tmp')
    OmegaConf.save(snapshot, tmp)
    tmp.replace(path)


def main():
    args = arguments()
    stage, dry = args.stage, args.dry_run
    if stage == 'prepare-data':
        if args.num_gpus is not None or args.config or args.set or args.overrides or any(
                getattr(args, name.replace('-', '_')) is not None for name in FLAGS):
            raise ValueError('--prepare-data runs once on CPU and uses the bundle environment variables')
        run([sys.executable, OFFLINE / 'prepare_faas82.py'], dry)
        return
    cfg, summary = resolve(args)
    if stage == 'inspect':
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    if stage not in ('cache', 'label'):
        print(json.dumps(summary, sort_keys=True))
    if stage == 'check':
        check_inputs(cfg)
        return
    offline = stage in ('cache', 'label')
    nodes, gpus = cfg.downstream.nodes, cfg.downstream.gpus
    if offline and not (args.config or args.num_gpus or args.nodes or args.gpus_per_node or any(
            item.startswith(('downstream.nodes=', 'downstream.gpus=')) for item in args.set + args.overrides)):
        nodes, gpus = offline_layout()
    rank, launch = topology(nodes, gpus, dry)
    root = Path(os.environ['OPENWAM_RUN_ROOT'])
    if not offline and not dry and not cfg.training.resume_ckpt_path:
        if (root / 'training-complete.json').exists() or Path(cfg.training.output_path).exists():
            raise ValueError(f'Existing training output under {root}. Use --resume DIR or a fresh OPENWAM_RUN_ROOT.')
    if offline or stage == 'all':
        print(f'DexJoCo-X {stage} nodes={nodes} gpus_per_node={gpus}')
        for key in ('DEXJOCO_BUNDLE', 'DEXJOCO_PREPARED_ROOT', 'OPENLAM_TEACHER', 'DEXJOCO_LA_LABELS',
                    'DEXJOCO_FRAME_CACHE', 'DEXJOCO_FEATURE_CACHE'):
            print(f'{key}={os.environ[key]}')
        run([*launch, OFFLINE / 'offline_stages.py', '--' + stage], dry)
        if offline:
            return
        stats = Path(os.environ['DEXJOCO_LA_LABELS']) / 'la_normalization.json'
        if not os.getenv('DEXJOCO_EXPLICIT_STATS') and stats.is_file():
            os.environ['OPENWAM_LA_FROZEN_STATS'] = str(stats)
    path = root / 'launch' / f'node{rank}.yaml'
    command = [*launch, TRAIN / 'train.py', '--config-path', path.parent, '--config-name', path.stem]
    print(f'DexJoCo-X node={rank}/{nodes} resolved_config={path}')
    if dry:
        run(command, True)
        return
    check_gpu(cfg)
    check_inputs(cfg)
    save_config(cfg, path)
    (root / 'logs').mkdir(exist_ok=True)
    for key in ('WANDB_DIR', 'WANDB_CACHE_DIR', 'WANDB_DATA_DIR', 'TORCHINDUCTOR_CACHE_DIR',
                'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR'):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(['tee', '-a', root / 'logs' / f'node{rank}.log'], stdin=subprocess.PIPE) as tee:
        subprocess.run(command, cwd=root, stdout=tee.stdin, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    except (ValueError, FileNotFoundError, OmegaConfBaseException, HydraException) as exc:
        raise SystemExit(f'DexJoCo-X: {exc}') from None
