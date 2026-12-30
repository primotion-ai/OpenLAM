"""CPU contract tests for the six defaults, YAML, CLI and the worker's Hydra input."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from check_resume_preset import check_resume
from launch_dexjocox import CODE, arguments, resolve, save_config


def plan(*args):
    with patch.object(sys, 'argv', ['dexjoco', *args]), patch.dict(os.environ):
        return resolve(arguments())


def test_defaults():
    # Table 17. Keep the expected values independent of the preset YAML.
    presets = [
        (2048, 'modality_causal', 0.1),
        (4096, 'modality_causal', 0.1),
        (4096, 'video_la_mutual', 0.1),
        (4096, 'full_mutual', 0.1),
        (4096, 'video_la_mutual', 1.0),
        (4096, 'modality_causal', 1.0),
    ]
    for n, expected in enumerate(presets, 1):
        cfg, summary = plan('--config', str(CODE.parent / str(n) / 'config.yaml'))
        assert cfg.downstream.ablation_id == summary['experiment'] == n
        assert (cfg.la.hidden_dim, cfg.la.attention_mode, cfg.la.loss_weight) == expected
        mask = 'mutual' if n == 4 else 'action_sees_video'
        assert cfg.model.architecture.attention_mask_mode == mask
        training = cfg.training
        world = cfg.downstream.nodes * cfg.downstream.gpus
        assert summary['world_size'] == world
        assert summary['global_batch_size'] == world * training.batch_size * training.gradient_accumulation_steps
        assert summary['width'] == cfg.la.hidden_dim and summary['attention'] == cfg.la.attention_mode
        assert summary['la_loss_weight'] == cfg.la.loss_weight


def test_resume_settings():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        state = folder / 'accel_state_step_2000'
        state.mkdir()
        (state / 'trainer_state.json').write_text('{}')
        cfg, _ = plan()
        saved = cfg.copy()
        saved.downstream.ablation_id = 'custom'
        OmegaConf.save(saved, folder / 'config.yaml')
        check_resume(folder, cfg)
        for section, field, value in [
            ('la', 'loss_weight', cfg.la.loss_weight + 1),
            ('la', 'attention_mode', 'invalid'),
            ('downstream', 'nodes', cfg.downstream.nodes + 1),
            ('training', 'batch_size', cfg.training.batch_size + 1),
        ]:
            wrong = cfg.copy()
            wrong[section][field] = value
            try:
                check_resume(folder, wrong)
            except SystemExit as exc:
                assert f'{section} differs' in str(exc)
            else:
                raise AssertionError(f'Accepted inconsistent {section}.{field}')


def test_overrides():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        yaml = folder / 'custom.yaml'
        yaml.write_text('training:\n  batch_size: 8\n  learning_rate: 5.0e-5\nla:\n  hidden_dim: 2048\n')
        cfg, summary = plan('--config', str(yaml), '--num-gpus', '8', '--nodes', '1', '--batch-size', '16',
                            '--gradient-accumulation-steps', '4', '--max-steps', '20000',
                            '--la-loss-weight', '0.2', '--attention-mode', 'full_mutual',
                            'training.save_steps=500', 'project.seed=123')
        assert (cfg.downstream.nodes, cfg.downstream.gpus) == (1, 8)
        assert (cfg.training.learning_rate, cfg.training.save_steps) == (5e-5, 500)
        assert (summary['global_batch_size'], summary['optimizer_steps']) == (512, 20000)
        assert cfg.dataloader.seed == 123 and cfg.la.loss_weight == 0.2
        assert cfg.la.ffn_dim == 8192 and cfg.model.architecture.attention_mask_mode == 'mutual'
        save_config(cfg, folder / 'worker.yaml')
        with initialize_config_dir(config_dir=str(folder), version_base=None):
            assert compose(config_name='worker') == cfg
        cfg, _ = plan('--num-epochs', '2', '--la-loss-weight', '0')
        assert cfg.training.max_steps is None and cfg.training.num_epochs == 2
        assert cfg.la.loss_weight == 0
        (folder / 'episodes.json').write_text('[{"split": "train", "steps": 7}]')
        _, summary = plan('--num-epochs', '3', '--batch-size', '1', '--num-gpus', '1',
                          '--gradient-accumulation-steps', '2', f'dataloader.dataset_dir={folder}')
        assert summary['optimizer_steps'] == 12 and summary['sample_presentations'] == 21


def test_guards():
    for field in ('training.batch_size=0', 'training.max_steps=-1', 'training.typo=123',
                  'training.gradient_accumulation_steps=0', 'la.loss_weight=-0.1',
                  'la.cameras=[front,wrist_right,wrist_left]', 'la.frame_gap=2',
                  'dataloader.video_stride=2', 'model.architecture.action_dim=80',
                  'la.ffn_dim=256', 'la.tokens=32', 'la.per_view_input_dim=1024'):
        try:
            plan(field)
        except (ValueError, OmegaConfBaseException):
            continue
        raise AssertionError(f'Invalid field accepted: {field}')


if __name__ == '__main__':
    test_defaults()
    test_resume_settings()
    test_overrides()
    test_guards()
    print('PASS DexJoCo-X defaults, override precedence, worker config and input guards')
