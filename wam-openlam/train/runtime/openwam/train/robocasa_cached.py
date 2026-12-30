"""RoboCasa cache adapter for the shared Accelerate OpenWAM training loop."""
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from lam_scaling.downstream.openwam.data.batch import collate_cached, training_inputs
from lam_scaling.downstream.openwam.data.legacy_cache import build_dataset
from lam_scaling.downstream.openwam.data.sampling import EpochBatches
from openwam.train.openwam_trainer import OpenWAMTrainer


def dataset_for(cfg, split):
    native = cfg.downstream.method == "baseline"
    recipe = SimpleNamespace(
        data=cfg.dataloader,
        model=SimpleNamespace(
            architecture="native_video_action" if native else "video_la_action",
            representation="none" if native else cfg.la.representation,
        ),
        teacher=cfg.get("teacher"),
    )
    dataset = build_dataset(recipe, split)
    root = cfg.dataloader.cache if split == "train" else cfg.dataloader.validation_cache
    dataset.normalization_stats_path = str(Path(root) / "normalization_stats.npy")
    return dataset


class ContinuousWindows(Sampler):
    """Accelerate assigns consecutive microbatches of each global batch to ranks."""
    def __init__(self, windows, steps, global_batch, seed):
        self.windows, self.steps, self.global_batch, self.seed = windows, steps, global_batch, seed

    def __len__(self):
        return self.steps * self.global_batch

    def __iter__(self):
        for batch in EpochBatches(self.windows, 0, self.steps, self.global_batch,
                                  self.global_batch, 0, 1, self.seed):
            yield from batch


class RoboCasaCachedTrainer(OpenWAMTrainer):
    def __init__(self, cfg, accelerator, dataset):
        super().__init__(cfg, accelerator, dataset)
        self.validation = dataset_for(cfg, "val")
        ids = {(r["repo"], r["episode"]) for r in dataset.rows}
        if any((r["repo"], r["episode"]) in ids for r in self.validation.rows):
            raise ValueError("RoboCasa train and validation episodes overlap")

    def log_step(self, **kwargs):
        super().log_step(**kwargs)
        if self.accelerator.is_main_process:
            row = dict(step=kwargs["global_step"], lr=kwargs["lr"], **kwargs["metrics"])
            with (Path(kwargs["output_path"])/"steps.jsonl").open("a") as stream:
                print(json.dumps(row), file=stream)

    def build_dataloader(self, batch_size):
        cfg = self.cfg
        sampler = ContinuousWindows(len(self.dataset), cfg.training.max_steps,
                                    batch_size * self.accelerator.num_processes, cfg.project.seed)
        return DataLoader(self.dataset, batch_size=batch_size, sampler=sampler,
                          num_workers=cfg.training.dataset_num_workers, pin_memory=True,
                          persistent_workers=bool(cfg.training.dataset_num_workers),
                          collate_fn=partial(collate_cached, context_padding_multiple=128))

    def build_lr_scheduler(self, optimizer, total_opt_steps, debug=False):
        from lam_scaling.downstream.openwam.runtime.trainer import learning_rate
        t, profile = self.cfg.training, self.cfg.downstream
        # One scheduler advance per completed optimizer update, including on resume.
        self.accelerator.step_scheduler_with_optimizer = False
        def factor(completed):
            return learning_rate(completed + 1, total_opt_steps, profile.warmup_steps,
                                 t.learning_rate, t.learning_rate*t.lr_min_ratio,
                                 profile.initial_lr) / t.learning_rate
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def compute_loss(self, batch):
        inputs = training_inputs(batch, self.accelerator.device, "video_la_action",
                                 use_gradient_checkpointing=self.cfg.training.use_gradient_checkpointing)
        weights = dict(lambda_action=self.lambda_action, lambda_video=self.lambda_video)
        if self.cfg.get("la"):
            weights["lambda_la"] = self.cfg.la.loss_weight
        result = self.architecture.compute_loss(**inputs, **weights)
        losses = dict(total=result["loss"], video=result["loss_video"], action=result["loss_action"])
        if "loss_la" in result:
            losses["la"] = result["loss_la"]
        return losses

    @torch.no_grad()
    def validate_cached(self, step, output):
        accelerator = self.accelerator
        model = accelerator.unwrap_model(self.architecture)
        modes = [(m, m.training) for m in model.modules()]
        indices = np.random.default_rng(20261029).choice(
            len(self.validation), self.cfg.downstream.validate_samples, replace=False
        )[accelerator.process_index::accelerator.num_processes]
        bs = self.cfg.training.batch_size
        fields = ["total", "video", "action"] + (["la"] if self.cfg.get("la") else [])
        totals = torch.zeros(1 + len(fields), device=accelerator.device)
        try:
            for module, _ in modes:
                module.training = False
            with torch.random.fork_rng(devices=[accelerator.local_process_index]):
                torch.manual_seed(12345 + accelerator.process_index)
                for start in range(0, len(indices), bs):
                    items = [self.validation[int(i)] for i in indices[start:start+bs]]
                    with accelerator.autocast():
                        losses = self.compute_loss(collate_cached(items, 128))
                    totals[0] += len(items)
                    totals[1:] += len(items)*torch.stack([losses[k].detach().float() for k in fields])
            totals = accelerator.reduce(totals, reduction="sum")
            if not torch.isfinite(totals).all():
                raise FloatingPointError("Nonfinite validation loss")
            if accelerator.is_main_process:
                row = dict(step=step, samples=int(totals[0]), **dict(zip(fields,(totals[1:]/totals[0]).tolist())))
                with (Path(output)/"validation.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
        finally:
            for module, training in modes:
                module.training = training
