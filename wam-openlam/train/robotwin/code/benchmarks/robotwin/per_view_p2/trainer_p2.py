"""RoboTwin cached trainer with per-view P2 velocity supervision."""
from collections import OrderedDict

from openwam.train.openwam_trainer import OpenWAMTrainer
from openwam.train.robocasa_cached import RoboCasaCachedTrainer
from robotwin_p2 import RoboTwinP2, velocity_objective
from trainer import LiberoTrainer


class RoboTwinTrainer(LiberoTrainer):
    def __init__(self, cfg, accelerator, dataset):
        OpenWAMTrainer.__init__(self, cfg, accelerator, dataset)
        self.architecture.__class__ = RoboTwinP2
        self.architecture.attach(cfg.la.expert_dim)
        self.architecture.la_objective = velocity_objective(cfg.la)
        self.architecture.init_training_schedulers(1000)
        self.prompts = OrderedDict()
        accelerator.dataloader_config.use_seedable_sampler = True
        accelerator.dataloader_config.data_seed = cfg.project.seed

    def build_dataloader(self, batch_size):
        loader = super().build_dataloader(batch_size)
        loader.prefetch_factor = self.cfg.training.prefetch_factor
        return loader

    def text_context(self, prompts):
        # Keep OpenWAM's encoder and random instruction sampling. Bound GPU
        # residency for the 159k distinct seen prompts in the clean split.
        context = super().text_context(prompts)
        for prompt in prompts:
            self.prompts.move_to_end(prompt)
        while len(self.prompts) > 256:
            self.prompts.popitem(last=False)
        return context

    def log_step(self, **kwargs):
        RoboCasaCachedTrainer.log_step(self, **kwargs)
        if hasattr(self, "_steps") and hasattr(self, "report_input_time"):
            self.report_input_time(kwargs["global_step"])
        if self.accelerator.is_main_process:
            m = kwargs["metrics"]
            print(f"[RoboTwin SFT] step={kwargs['global_step']}/{self.cfg.training.max_steps} "
                  f"loss_video={m['loss_video']:.6f} loss_action={m['loss_action']:.6f} "
                  f"loss_la={m['loss_la']:.6f} loss_total={m['loss_total']:.6f} "
                  f"grad_norm={m['grad_norm']:.5f} lr={kwargs['lr']:.3e}", flush=True)
