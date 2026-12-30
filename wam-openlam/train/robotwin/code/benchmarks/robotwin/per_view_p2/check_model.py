"""CPU checks: P2 masks/loss, meta shapes, real batch flow and resume guards.

Run through the training launcher with --check-model (default batch 256).
This does not allocate or train the full model on a GPU.
"""

def check_model(cfg, validate_resume_config, data_checks=True):
    import os, sys
    sys.path.append(os.environ['OPENWAM_MAIN'] + '/tests')
    from pathlib import Path
    import json, torch
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from robotwin_p2 import RoboTwinP2, LAYOUT, WIDTH
    from trainer_p2 import RoboTwinTrainer
    from trainer import LiberoTrainer
    from openwam.model.latent_action.per_view import PerViewHeads
    from openwam.model.latent_action.concat4096 import joint_mask
    from openwam.model.architectures.utils.mask_modes import build_cross_modal_attention_mask
    from openwam.model.video_backbone.wan_backbone import WanBase
    from openwam.model.action_backbone.scheduler import ActionScheduler
    from openwam.model.latent_action.faas82_la4096 import la_objective
    from check_dexjocox_perview_p2 import check_forward
    torch.manual_seed(42)
    assert RoboTwinTrainer.compute_loss is LiberoTrainer.compute_loss
    for name, cls, layout, c in [('robotwin', RoboTwinP2, LAYOUT, cfg)]:
        n = layout.count
        assert (c.training.lambda_video, c.la.loss_weight, c.training.lambda_action) == (1.0, 0.1, 1.0)
        assert (layout.modality_causal, layout.separate_tokens, c.la.tokens) == (True, True, 32 * n)
        with torch.no_grad():
            heads = PerViewHeads(1, layout)
            x = torch.zeros(1, 32, n, 7168)
            for j, head in enumerate(heads.encoders):
                head.weight.zero_()
                head.weight[0, 0] = 1
                head.bias.fill_(j)
                x[:, :, j, 0] = torch.arange(32) * 10
            available = torch.ones(1, 32, n, dtype=torch.bool)
            actual = heads.encode(x.flatten(-2), available).flatten()
            assert actual.tolist() == [float(10 * t + v) for t in range(32) for v in range(n)]
        vb = SimpleNamespace(video_attention_mask_mode=c.model.architecture.video_attention_mask_mode)
        vb.build_video_to_video_mask = lambda **kw: WanBase.build_video_to_video_mask(vb, **kw)
        v, a = (6, 32)
        mask0 = build_cross_modal_attention_mask(vb, s_video=v, s_action=a, video_tokens_per_frame=2, mode=c.model.architecture.attention_mask_mode, device=torch.device('cpu'))
        for tail in (0, 31):
            flags = available.clone()
            if tail:
                flags[:, -tail:] = False
            m = joint_mask(mask0, v, a, flags.flatten(1, 2).unsqueeze(-1), modality_causal=layout.modality_causal)[0, 0]
            end = v + n * 32
            expected = torch.ones_like(m)
            expected[:2, 2:] = False
            expected[2:v, v:] = False
            expected[v:end, end:] = False
            if tail:
                expected[:, end - n * tail:end] = False
            assert torch.equal(m, expected)

        class Probe(cls):

            def __init__(self):
                torch.nn.Module.__init__(self)
                self._dtype = torch.float32
                self._device = torch.device('cpu')
                self.s = ActionScheduler()
                self.s.set_timesteps(1000, training=True)
                self.video_backbone = SimpleNamespace(scheduler=self.s)
                self.action_backbone = SimpleNamespace(scheduler=self.s)

            def forward(self, action, at, **inputs):
                target, valid = self.__dict__['_pending_la']
                assert valid.shape == (1, 32, n, 2)
                assert valid[..., 1].sum() == n
                pred = torch.full_like(target, 500.0)
                pred[:, 0] = 1.0
                ids = torch.tensor([600])
                self.__dict__['_computed_la_loss'], self.__dict__['_la_noise_bins'] = la_objective(pred, target, valid[..., 1], ids, self.s)
                return (torch.zeros_like(inputs['latents']), torch.zeros_like(action))
        p = Probe()
        valid = torch.zeros(1, 32, 1, dtype=torch.bool)
        valid[:, 0] = True
        out = p.compute_loss(la_targets=torch.zeros(1, 32, n * 7168), la_valid=valid, actions=torch.randn(1, 32, 80), input_latents=torch.randn(1, 2, 3, 2, 2), lambda_video=c.training.lambda_video, lambda_la=c.la.loss_weight, lambda_action=c.training.lambda_action)
        torch.testing.assert_close(out['loss_la'], p.s.training_weight(torch.tensor([600])).squeeze())
        torch.testing.assert_close(out['loss'], out['loss_video'] + 0.1 * out['loss_la'] + out['loss_action'])
        print(name, 'tokens', len(actual), 'ordered first', actual[:2 * n].tolist(), 'mask + padding PASS', 'loss residual', float(out['loss'] - (out['loss_video'] + 0.1 * out['loss_la'] + out['loss_action'])))
    check_forward(LAYOUT)
    import torch, numpy as np, h5py
    from data_rt import RoboTwinDataset, VIEWS, _read_eef_actions, raw_path
    from robotwin_p2 import LAYOUT, velocity_objective
    from openwam.model.latent_action.faas82_la4096 import noise_teacher, la_objective
    from openwam.model.action_backbone.separate_action_dit import ActionDiT
    from openwam.model.latent_action.faas82_la4096 import make_la_branch
    from check_dexjocox_perview_p2 import check_forward, check_heads_and_mask
    assert cfg.training.batch_size * cfg.downstream.gpus == 256 and cfg.training.max_steps == 10675 and (cfg.downstream.warmup_steps == 534)
    assert (cfg.la.expert_dim, WIDTH, cfg.downstream.gpus, cfg.training.batch_size) in {(4096, 4096, 32, 8), (4096, 4096, 16, 16)}
    check_heads_and_mask(LAYOUT)
    with torch.device('meta'):
        action = ActionDiT(action_dim=80, dim=1024, ffn_dim=4096, num_layers=30, num_heads=24, attn_head_dim=128, video_dim=3072, bridge_layers=tuple(range(30)), variant='joint_self_attn')
        branch = make_la_branch(action, WIDTH, LAYOUT)
        heads = branch.concat_heads
        assert len(heads.encoders) == len(heads.decoders) == 3
        assert len({id(head.weight) for head in heads.encoders}) == 3
        assert all(head.weight.shape == (4096, 7168) for head in heads.encoders)
        assert all(head.weight.shape == (7168, 4096) for head in heads.decoders)
        h = branch.concat_heads.encode(torch.empty(1, 32, 21504), torch.ones(1, 32, 3, dtype=torch.bool))
        assert h.shape == (1, 96, 4096)
        state = branch.prepare_state(h, torch.empty(1), context=torch.empty(1, 2, 4096))
        for i in range(30):
            q, k, v, post = branch.pre_attn_at_layer(i, state)
            assert q.shape == k.shape == v.shape == (1, 96, 3072)
            state = branch.post_attn_at_layer(i, state, q, post)
        assert branch.concat_heads.decode(branch.extract_prediction(state)).shape == (1, 32, 21504)
    if not data_checks:
        validate_resume_config(cfg, cfg)
        changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        changed.la.expert_dim = 2048
        try:
            validate_resume_config(changed, cfg)
        except ValueError as e:
            assert 'la' in str(e)
        else:
            raise AssertionError('Accepted a 2048-wide checkpoint for the 4096-wide experiment')
        print('PASS LA4096 independent heads, 30-layer shapes, P2 masks/loss and incompatible-resume guard')
        print('Real video-cache/data-loader checks not requested; run --check-model after cache preparation')
        return
    dataset = RoboTwinDataset(cfg)
    # Recompute the statistics actually used by the min-max action normalizer.
    # Rot6D is deliberately passed through, as in the official RoboTwin reader.
    rotation_dims = list(range(3, 9)) + list(range(13, 19))
    for key, reduce, rotation_limit in (('min', np.min, -1.), ('max', np.max, 1.)):
        expected_stats = reduce(dataset.states, axis=0).astype(np.float64)
        expected_stats[rotation_dims] = rotation_limit
        np.testing.assert_array_equal(dataset.normalization_stats[key], expected_stats)
    print('PASS action min/max recomputed over all 551393 cached EEF states; Rot6D passes through')
    for ep in (0, len(dataset.episodes) // 2, len(dataset.episodes) - 1):
        rows = dataset.episodes[ep]
        paths = dataset.paths[ep][1]
        index = dataset.ends[ep - 1] if ep else 0
        s = dataset[index]
        record = rows[VIEWS[0]]
        with h5py.File(raw_path(record)) as f:
            aliases = {}
            for side in ('left', 'right'):
                for raw, dest in [('ee_poses', 'endpose'), ('ee_joint_states', 'gripper')]:
                    key = f'{side}_{raw}'
                    st = f[f'state/{key}'][:]
                    ac = f[f'action/{key}'][:]
                    np.testing.assert_array_equal(st[1:], ac[:-1])
                    aliases[f'endpose/{side}_{dest}'] = np.concatenate([st, ac[-1:]])
            eef = _read_eef_actions(aliases)
            norm = dataset.normalizer.normalize(eef[:33].astype(np.float32))
            idx = list(range(10)) + list(range(34, 44))
            np.testing.assert_allclose(s['actions'][:, idx], norm[1:], atol=2e-06)
            np.testing.assert_allclose(s['proprio'][idx], norm[0], atol=2e-06)
        for j, c in enumerate(VIEWS):
            row = rows[c]
            assert row['camera'] == c and row['episode_id'] == record['episode_id']
            np.testing.assert_array_equal(s['la_targets'].unflatten(-1, (3, 7168))[:, j], np.load(paths[j], mmap_mode='r')[:32].reshape(32, 7168))
    s = dataset[len(dataset) - 1]
    # The final window has two actions but no supervised future video latent.
    action_pad = s['action_is_pad'][None]
    action_pred = torch.where(action_pad, 500., 1.)
    ids = torch.tensor([600])
    action_loss = p._compute_action_loss(action_pred, torch.zeros_like(action_pred), ids, p.s,
                                         dict(action_is_pad=action_pad), torch.device('cpu'))
    torch.testing.assert_close(action_loss, p.s.training_weight(ids).squeeze())
    video_pred = torch.full((1, 2, 3, 2, 2), 500.)
    video_loss = p._compute_video_loss(video_pred, torch.zeros_like(video_pred), ids,
                                      dict(video_is_pad=s['video_is_pad'][None],
                                           first_frame_latents=video_pred[:, :, :1]), torch.device('cpu'))
    torch.testing.assert_close(video_loss, torch.tensor(0.))
    print('PASS actual video/action loss excludes padded frames and inactive action dimensions')
    valid = s['la_valid'][None].unsqueeze(-1).expand(1, 32, 3, 2)
    sched = ActionScheduler()
    sched.set_timesteps(1000, shift=5, training=True)
    noisy, t, ids, target, mask, available = noise_teacher(s['la_targets'][None], valid, sched, 'cpu', torch.float32, velocity_objective(cfg.la), LAYOUT)
    heads = PerViewHeads(8, LAYOUT)
    prediction = heads.decode(heads.encode(noisy, available))
    loss, _ = la_objective(prediction, target, mask, ids, sched)
    expected = (prediction[:, 0] - target[:, 0]).square().mean() * sched.training_weight(ids).squeeze()
    torch.testing.assert_close(loss, expected)
    (0.1 * loss).backward()
    assert all((torch.isfinite(h.weight.grad).all() and h.weight.grad.count_nonzero() for h in heads.encoders))
    print('PASS: RoboTwin training settings, raw EEF and three-view labels, temporal/view ordering, perturbation/mask, 30-layer meta shapes, masked velocity objective and gradients')
    from accelerate.data_loader import prepare_data_loader
    from lam_scaling.downstream.openwam.data.batch import training_inputs
    from torch.utils.data import SequentialSampler
    trainer = object.__new__(RoboTwinTrainer)
    trainer.cfg = cfg
    trainer.dataset = dataset
    for workers in (0, 2):
        cfg.training.dataset_num_workers = workers
        cfg.training.prefetch_factor = 1 if workers else None
        loader = trainer.build_dataloader(2)
        # Fix indices so differing epoch tensors cannot be explained by shuffle.
        loader.batch_sampler.sampler = SequentialSampler(dataset)
        first_latents = []
        for epoch in (0, 4):
            dataset.set_epoch(epoch)
            loader.generator.manual_seed(42)
            batch = next(iter(loader))
            assert batch['actions'].shape == (2, 32, 80)
            assert batch['la_targets'].shape == (2, 32, 21504)
            assert batch['la_valid'].shape == (2, 32, 1)
            expected_samples = [dataset[i] for i in range(2)]
            for key in ('input_latents', 'actions', 'la_targets', 'la_valid', 'video_is_pad'):
                torch.testing.assert_close(batch[key], torch.stack([sample[key] for sample in expected_samples]),
                                           rtol=0, atol=0)
            batch.pop('prompt')
            batch.update(context=torch.zeros(2, 1, 4096), seq_lens=torch.ones(2, dtype=torch.long), context_mask=torch.ones(2, 1, dtype=torch.bool))
            inputs = training_inputs(batch, torch.device('cpu'), 'video_la_action')
            assert inputs['first_frame_latents'].shape == (2, 48, 1, 24, 20)
            assert inputs['video_is_pad'].shape == (2, 2)
            first_latents.append(inputs['input_latents'].clone())
        assert not torch.equal(*first_latents)
        if workers:
            loader._iterator._shutdown_workers()
        print('PASS actual DataLoader + training_inputs workers', workers, 'epochs 0 and 4')
    cfg.training.dataset_num_workers = 0
    cfg.training.prefetch_factor = None
    dataset.set_epoch(0)
    for rank in (0, cfg.downstream.gpus - 1):
        loader = trainer.build_dataloader(cfg.training.batch_size)
        prepared = prepare_data_loader(loader, device=torch.device('cpu'), num_processes=cfg.downstream.gpus, process_index=rank, split_batches=False, put_on_device=False, use_seedable_sampler=True, data_seed=42)
        assert len(prepared) == 2135
    print(f'PASS Accelerate rank 0/{cfg.downstream.gpus-1} length 2135, total 10675 optimizer updates, CUDA:', torch.cuda.is_available())
    validate_resume_config(cfg, cfg)
    for key in ('training.learning_rate', 'training.lambda_video', 'training.adam_betas', 'dataloader.unify_action_map', 'model.architecture.video_attention_mask_mode'):
        changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.update(changed, key, None)
        try:
            validate_resume_config(changed, cfg)
        except ValueError as e:
            assert key in str(e)
        else:
            raise AssertionError('Accepted incompatible resume ' + key)
    print('PASS resume rejects changed LR, loss, optimizer, action mapping, attention')
    changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    changed.la.expert_dim = 2048
    try:
        validate_resume_config(changed, cfg)
    except ValueError as e:
        assert 'la' in str(e)
    else:
        raise AssertionError('Accepted a 2048-wide checkpoint for the 4096-wide experiment')
    print('PASS resume rejects the old 2048-wide LA configuration')
