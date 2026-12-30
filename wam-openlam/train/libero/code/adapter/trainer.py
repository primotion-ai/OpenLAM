"""Adapt the LIBERO cached samples to the main training loop."""

import torch
from torch.utils.data import DataLoader
from openwam.train.openwam_trainer import OpenWAMTrainer
from openwam.train.robocasa_cached import RoboCasaCachedTrainer
from openwam.model.video_backbone.wan.encode import encode_text
from lam_scaling.downstream.openwam.data.batch import training_inputs
from model import LiberoLA


class LiberoTrainer(RoboCasaCachedTrainer):
    def __init__(self, cfg, accelerator, dataset):
        # Use shared logging and LR scheduling. The immediate parent's constructor
        # creates a RoboCasa validation dataset; LIBERO supplies its own dataset.
        OpenWAMTrainer.__init__(self, cfg, accelerator, dataset)
        # Foundation weights have loaded; resume restores full state after prepare.
        self.architecture.__class__ = LiberoLA
        self.architecture.attach(cfg.la.expert_dim)
        self.architecture.init_training_schedulers(1000)
        self.prompts = {}
        accelerator.dataloader_config.use_seedable_sampler = True
        accelerator.dataloader_config.data_seed = cfg.project.seed

    def log_step(self, **kwargs):
        super().log_step(**kwargs)
        if self.accelerator.is_main_process:
            metrics = kwargs["metrics"]
            print(
                f"[LIBERO SFT] step={kwargs['global_step']}/{self.cfg.training.max_steps} "
                f"loss_video={metrics['loss_video']:.6f} loss_action={metrics['loss_action']:.6f} "
                f"loss_la={metrics['loss_la']:.6f} loss_total={metrics['loss_total']:.6f}",
                flush=True,
            )

    def build_dataloader(self, batch_size):
        workers = self.cfg.training.dataset_num_workers
        return DataLoader(self.dataset, batch_size=batch_size, shuffle=True,
                          generator=torch.Generator().manual_seed(self.cfg.project.seed),
                          num_workers=workers, persistent_workers=bool(workers),
                          prefetch_factor=1 if workers else None, pin_memory=True)

    @torch.no_grad()
    def text_context(self, prompts):
        video = self.accelerator.unwrap_model(self.architecture).video_backbone
        missing = list(dict.fromkeys(p for p in prompts if p not in self.prompts))
        for i in range(0, len(missing), 8):
            group = missing[i:i + 8]
            context, lengths = encode_text(group, tokenizer=video._tokenizer,
                                           text_encoder=video.text_encoder.eval(), device=self.accelerator.device)
            for j, (prompt, n) in enumerate(zip(group, lengths.tolist())):
                self.prompts[prompt] = context[j, :n].detach().to(torch.bfloat16).clone()
        lengths = torch.tensor([len(self.prompts[p]) for p in prompts], device=self.accelerator.device)
        width = (max(len(self.prompts[p]) for p in prompts) + 127) // 128 * 128
        context = self.prompts[prompts[0]].new_zeros((len(prompts), width, 4096))
        for i, prompt in enumerate(prompts):
            row = self.prompts[prompt]
            context[i, :len(row)] = row
        return dict(context=context, seq_lens=lengths, context_mask=torch.arange(width, device=lengths.device)[None] < lengths[:, None])

    def compute_loss(self, batch):
        batch = dict(batch)
        batch.update(self.text_context(batch.pop("prompt")))
        inputs = training_inputs(batch, self.accelerator.device, "video_la_action",
                                 use_gradient_checkpointing=self.cfg.training.use_gradient_checkpointing)
        out = self.architecture.compute_loss(**inputs, lambda_video=self.lambda_video,
                                             lambda_action=self.lambda_action, lambda_la=self.cfg.la.loss_weight)
        return dict(total=out["loss"], video=out["loss_video"], action=out["loss_action"], la=out["loss_la"])
