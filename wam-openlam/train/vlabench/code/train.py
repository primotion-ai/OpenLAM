"""VLABench per-view P2 velocity training on the reference OpenWAM release."""
import argparse
import importlib.util
import os
from pathlib import Path

import torch
import numpy as np
from omegaconf import OmegaConf

from contract import CAMERAS, DATA, METHOD, SOURCE, WORK, digest, read_json, teacher_identity, write_json
from dataset import LabelCache, VLABenchWithLA
from model import LAYOUT, VLABenchP2, velocity_objective
from openwam.dataloader.vlabench import VLABenchDataset
from openwam.train.openwam_trainer import OpenWAMTrainer
from openwam.train.robocasa_cached import RoboCasaCachedTrainer
from openwam.train.utils.seeding import seed_everything


DEFAULT_RECIPE = "14gpu-6000"
RECIPES = {
    DEFAULT_RECIPE: (2, 14, 14, 6000),
    "4gpu-6000": (1, 4, 49, 6000),
}


def build_dataset(cfg, labels=None):
    data = OmegaConf.to_container(cfg.dataloader, resolve=True)
    data.pop("type")
    reader_class = VLABenchWithLA if labels else VLABenchDataset
    dataset = reader_class(**data)
    if labels:
        dataset.attach_labels(labels)
    return dataset


def configuration(dataset, labels, teacher, label_root, recipe=DEFAULT_RECIPE):
    nodes, gpus, batch_size, steps = RECIPES[recipe]
    cfg = OmegaConf.load(SOURCE / "presets/downstream/post-training.yaml")
    cfg.dataloader = OmegaConf.load(SOURCE / "configs/dataloader/vlabench.yaml")
    cfg.dataloader.dataset_dir = str(DATA)
    cfg.dataloader.color_jitter = dict(enabled=True, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0)
    cfg.training.update(dict(batch_size=batch_size, num_epochs=None, gradient_accumulation_steps=1,
                             learning_rate=1e-4, lr_min_ratio=0.01, save_steps=1000,
                             initialize_model_on_cpu=True, use_gradient_checkpointing=True,
                             gradient_checkpointing_layers=30, dataset_num_workers=4))
    cfg.training.max_steps = steps
    cfg.training.lr_schedule_total_optimizer_steps = cfg.training.max_steps
    if recipe == "4gpu-6000":
        cfg.training.save_full_states_for_resume = True
        cfg.training.retain_full_states_on_completion = True
        cfg.training.keep_last_k_ckpts = 3
    cfg.downstream = dict(benchmark="vlabench", method=METHOD, nodes=nodes, gpus=gpus,
                          global_batch=196, optimizer_steps=steps, sample_presentations=196 * steps,
                          train_windows=len(dataset), warmup_steps=steps // 20, initial_lr=0.0, validate_every=0)
    cfg.project.wandb.run_name = f"vlabench-p2-{gpus}gpu-bs196-step{steps}"
    cfg.la = dict(tokens=96, steps=32, cameras=list(CAMERAS), native_dim=21504, expert_dim=4096,
                  token_layout="per_view", attention_mode="modality_causal", prediction_type="velocity",
                  normalization="train_moments_v1", loss_weight=0.1,
                  stats=read_json(label_root / "la_stats.json"), teacher=teacher,
                  data_identity=dict(labels=labels.signature, alignment_video=read_json(WORK / "data_audit.json")["plan_sha256"]))
    velocity_objective(cfg.la)
    cfg.inference.update(dict(num_frames=33, video_num_frames=9, denoise_steps=20,
                              height=384, width=320, denoise_mode="sync"))
    return cfg


def validate_resume_config(saved, cfg):
    for name in ("la", "dataloader", "downstream", "training", "project"):
        previous = OmegaConf.to_container(saved[name], resolve=True) if name in saved else None
        current = OmegaConf.to_container(cfg[name], resolve=True) if name in cfg else None
        if name == "training" and previous is not None and current is not None:
            # A prior resume changes only the checkpoint source fields. Continue
            # to validate optimizer, schedule, batch, data and output settings.
            for key in ("finetune_ckpt_path", "resume_ckpt_path"):
                previous.pop(key, None)
                current.pop(key, None)
        if previous != current:
            raise ValueError(f"Resume configuration changed: {name}")


class VLABenchTrainer(OpenWAMTrainer):
    build_lr_scheduler = RoboCasaCachedTrainer.build_lr_scheduler

    def __init__(self, cfg, accelerator, dataset):
        super().__init__(cfg, accelerator, dataset)
        self.architecture.__class__ = VLABenchP2
        self.architecture.attach(cfg.la.expert_dim)
        self.architecture.init_training_schedulers(1000)
        self.architecture.la_objective = velocity_objective(cfg.la)
        accelerator.dataloader_config.use_seedable_sampler = True
        accelerator.dataloader_config.data_seed = cfg.project.seed

    def compute_loss(self, batch):
        model = self.accelerator.unwrap_model(self.architecture)
        raw = [{key: value for key, value in row.items() if key not in ("la_targets", "la_valid")} for row in batch]
        inputs = model.prepare_inputs(raw)
        result = self.architecture.compute_loss(
            **inputs, la_targets=torch.stack([row["la_targets"] for row in batch]),
            la_valid=torch.stack([row["la_valid"] for row in batch]),
            lambda_video=self.lambda_video, lambda_action=self.lambda_action, lambda_la=self.cfg.la.loss_weight)
        return dict(total=result["loss"], video=result["loss_video"], action=result["loss_action"], la=result["loss_la"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--check-data", action="store_true", help="CPU native reader check, teacher not required")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--recipe", choices=RECIPES, default=DEFAULT_RECIPE)
    args = parser.parse_args()
    reader_cfg = OmegaConf.create(dict(dataloader=OmegaConf.load(SOURCE / "configs/dataloader/vlabench.yaml")))
    reader_cfg.dataloader.dataset_dir = str(DATA)
    reader_cfg.dataloader.color_jitter = dict(enabled=True, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0)
    if args.check_data:
        reader = build_dataset(reader_cfg)
        checked = []
        for index in (0, len(reader) // 2, len(reader) - 1):
            sample = reader._getitem_impl(index)
            if tuple(sample["action"].shape) != (32, 80) or len(sample["video"]) != 9:
                raise ValueError("Native VLABench sample geometry differs from the P2 window")
            tiles = ((0, 0, 320, 256), (0, 256, 160, 384), (160, 256, 320, 384))
            for image in sample["video"]:
                if any(not np.asarray(image.crop(tile)).any() for tile in tiles):
                    raise ValueError("Decoded VLABench view has an empty camera tile")
            row = dict(index=index, action=list(sample["action"].shape), video_frames=len(sample["video"]),
                       prompt=sample["prompt"], all_camera_tiles_nonempty=True)
            checked.append(row)
            print(row)
        write_json(Path(os.environ["OPENWAM_RUN_ROOT"]) / "native_window_check.json", dict(windows=len(reader), samples=checked,
                   action_stats_sha256=digest(DATA / "meta/normalization_stats.npy"),
                   coverage="first, middle and final native windows"))
        return
    if not args.labels:
        parser.error("LAM training/inspect requires --labels")
    teacher = teacher_identity(args.labels)
    labels = LabelCache(args.labels, WORK / "vlabench_gap1.jsonl", teacher)
    dataset = build_dataset(reader_cfg, labels)
    cfg = configuration(dataset, labels, teacher, args.labels, args.recipe)
    if args.inspect:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world != cfg.downstream.gpus or world * cfg.training.batch_size * cfg.training.gradient_accumulation_steps != 196:
        raise ValueError(f"Expected {cfg.downstream.gpus} GPU workers x microbatch "
                         f"{cfg.training.batch_size} = global batch 196")
    if args.resume:
        saved = OmegaConf.load(args.resume / "config.yaml")
        validate_resume_config(saved, cfg)
        from openwam.train.utils.checkpointing import find_latest_accel_state
        if not find_latest_accel_state(str(args.resume)):
            raise FileNotFoundError("Resume requires a complete accel_state_step_*; weights alone cannot restore AdamW")
        cfg.training.finetune_ckpt_path = None
        cfg.training.resume_ckpt_path = str(args.resume.resolve())
    spec = importlib.util.spec_from_file_location("openwam_launcher", SOURCE / "scripts/train.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    seed_everything(cfg.project.seed, rank=int(os.environ["RANK"]))
    VLABenchTrainer(cfg, launcher._build_accelerator(cfg), dataset).train()


if __name__ == "__main__":
    main()
