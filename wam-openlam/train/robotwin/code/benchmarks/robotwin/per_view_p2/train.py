"""Train on clean RoboTwin windows with OpenWAM's per-view P2 LA stream."""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

import openwam
from clean_teacher import verify_contract
from data_rt import plan_signature, VIEWS, WINDOWS, RoboTwinDataset, digest, numeric_root, read_json
from loader_resources import loader_settings
from openwam.model.latent_action.normalization import SCHEMA
from openwam.train.utils.seeding import seed_everything
from robotwin_p2 import LAYOUT, METHOD, WIDTH, velocity_objective
from trainer_p2 import RoboTwinTrainer

MAIN = Path(os.environ["OPENWAM_MAIN"]).resolve()
DEFAULT_GLOBAL_BATCH = 256
EPOCHS = 5  # One published, independently augmented video cache per epoch.


def cache_records(allow_missing_video=False):
    plan_id = plan_signature()
    la_root = Path(os.environ["ROBOTWIN_LA_CACHE"])
    labels = read_json(la_root / "_SUCCESS.json")
    contract = read_json(la_root / "contract_rank_0.json")
    verify_contract(contract, labels["contract_sha256"])
    if (contract["plan_sha256"], contract["cameras"], labels["records"]) != (
        plan_id, [*VIEWS, "cam_third_view"], 10000
    ):
        raise ValueError("Unexpected RoboTwin LA plan, camera inventory or count")
    root = numeric_root() / plan_id
    actions = read_json(root / "_SUCCESS.json")
    if actions["plan"] != plan_id or actions["windows"] != WINDOWS:
        raise ValueError("Action cache and training plan disagree")
    stats_path = la_root / "la_stats.json"
    if not stats_path.is_file():
        stats_path = root / f"la_per_camera_{labels['contract_sha256']}.json"
    stats = read_json(stats_path)
    sources = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (
        MAIN / "configs/dataloader/robotwin.yaml",
        MAIN / "openwam/model/video_backbone/wan/models/vae.py",
        MAIN / "openwam/dataloader/transforms/multiview.py",
    )}
    video = []
    pending = []
    for epoch in range(EPOCHS):
        cache = Path(os.environ["ROBOTWIN_JITTER_ROOT"]) / f"epoch_{epoch}/robotwin_clean/video"
        if not all((cache / name).is_file() for name in ("manifest.json", "_SUCCESS.json")):
            if not allow_missing_video:
                raise FileNotFoundError(f"Video cache epoch {epoch} is not complete: {cache}. "
                                        "Use the 32-GPU launcher with --video-only.")
            pending.append(epoch)
            continue
        manifest = read_json(cache / "manifest.json")
        marker = read_json(cache / "_SUCCESS.json")
        if (manifest["plan_sha256"], manifest["layout"], manifest["window"], manifest["video_stride"],
            manifest["augmentation"]["epoch"], marker["samples"], marker["records"], digest(manifest)) != (
            plan_id, list(VIEWS), 33, 4, epoch, WINDOWS, 2500, marker["contract_sha256"]
        ):
            raise ValueError(f"Incompatible RoboTwin video cache at {cache}")
        augmentation = manifest["augmentation"]
        if any(manifest["code"][key] != sha for key, sha in sources.items()) or (
            augmentation["brightness"], augmentation["contrast"], augmentation["saturation"],
            augmentation["hue"], augmentation["seed"], manifest["window_stride"], manifest["shape"]
        ) != (0.2, 0.2, 0.2, 0.0, 42, 1, [48, 3, 24, 20]):
            raise ValueError(f"Video preprocessing differs from the release at {cache}")
        video.append(marker["contract_sha256"])
    signature = None if pending else digest(dict(actions=actions, video=video, la=labels["contract_sha256"], la_views=VIEWS))
    identity = dict(alignment_video=signature, labels=labels["contract_sha256"])
    if pending:
        identity["video_pending_epochs"] = pending
        print(f"[RoboTwin] video caches pending for epochs {pending}; configuration/model inspection only.", file=sys.stderr)
    return stats, identity, labels.get("teacher_step", contract.get("teacher_step"))


def configuration(smoke=False, allow_missing_video=False):
    if MAIN not in Path(openwam.__file__).resolve().parents:
        raise ImportError(f"Unexpected OpenWAM source: {openwam.__file__}")
    cfg = OmegaConf.load(MAIN / "presets/downstream/post-training.yaml")
    cfg.dataloader = OmegaConf.load(MAIN / "configs/dataloader/robotwin.yaml")
    reader = cfg.dataloader
    reader.dataset_dir = os.environ["ROBOTWIN_RAW_ROOT"]
    reader.variant = "clean_50"
    reader.color_jitter.enabled = True
    if (reader.action_mode, reader.unify_action, list(reader.unify_action_map), reader.normalize_mode,
        reader.num_frames, reader.video_stride, reader.window_stride, list(reader.camera_layout)) != (
        "eef", True, ["0-9", "34-43"], "min-max", 33, 4, 1, ["head_camera", "left_camera", "right_camera"]
    ):
        raise ValueError("RoboTwin reader differs from the cached window layout")
    cfg.model.architecture.update(dict(attention_mask_mode="mutual", video_attention_mask_mode="first_frame_causal"))
    nodes = int(os.environ["ROBOTWIN_NODES"])
    gpus = nodes * int(os.environ["ROBOTWIN_GPUS_PER_NODE"])
    if min(nodes, gpus) < 1:
        raise ValueError("Resource counts must be positive")
    if "ROBOTWIN_MICROBATCH" in os.environ:
        microbatch = int(os.environ["ROBOTWIN_MICROBATCH"])
    elif smoke:
        microbatch = 1
    else:
        microbatch, remainder = divmod(DEFAULT_GLOBAL_BATCH, gpus)
        if remainder:
            raise ValueError(f"Global batch {DEFAULT_GLOBAL_BATCH} cannot be divided across {gpus} GPUs. "
                             "Use a compatible topology or set ROBOTWIN_MICROBATCH for a different batch.")
    if microbatch < 1:
        raise ValueError("Per-GPU microbatch must be positive")
    updates = math.ceil(WINDOWS / (gpus * microbatch)) * EPOCHS
    t = cfg.training
    t.update(dict(num_epochs=EPOCHS, max_steps=3 if smoke else updates, batch_size=microbatch,
                  gradient_accumulation_steps=1, lr_schedule_total_optimizer_steps=updates,
                  learning_rate=1e-4, lr_min_ratio=0.01, save_steps=2 if smoke else 1000,
                  use_gradient_checkpointing=True, gradient_checkpointing_layers=30,
                  initialize_model_on_cpu=True, lambda_video=1., lambda_action=1.))
    if smoke:
        t.retain_full_states_on_completion = True  # Keep update 2 for a resume check.
    with redirect_stdout(sys.stderr):
        t.dataset_num_workers, t.prefetch_factor = loader_settings(microbatch)
    cfg.downstream = dict(benchmark="robotwin_clean", method=METHOD, nodes=nodes, gpus=gpus,
                          initial_lr=0., warmup_steps=math.ceil(updates * .05), validate_every=0)
    cfg.project.seed = 42
    cfg.project.wandb.run_name = f"robotwin-clean50k-perview{WIDTH}-p2-velocity-bs{gpus * microbatch}"
    stats, identity, teacher_step = cache_records(allow_missing_video)
    cfg.la = dict(tokens=96, steps=32, cameras=list(LAYOUT.cameras), native_dim=LAYOUT.dim,
                  expert_dim=WIDTH, joint_attention_dim=3072, token_layout="per_view",
                  attention_mode="modality_causal", prediction_type="velocity", loss_weight=.1,
                  teacher_step=teacher_step,
                  teacher_cache=os.environ["ROBOTWIN_LA_CACHE"], normalization=SCHEMA, stats=stats,
                  data_identity=identity)
    velocity_objective(cfg.la)  # Check the moments, label identity, order and layout before allocation.
    cfg.inference.update(dict(num_frames=33, video_num_frames=9, denoise_steps=20,
                              height=384, width=320, denoise_mode="sync"))
    return cfg


def check_windows(dataset):
    for epoch in (0, EPOCHS - 1):
        dataset.set_epoch(epoch)
        for index in (0, len(dataset) // 2, len(dataset) - 1):
            sample = dataset[index]
            for key, shape in dict(input_latents=(48, 3, 24, 20), actions=(32, 80),
                                   la_targets=(32, 21504), la_valid=(32, 1)).items():
                value = sample[key]
                if value.shape != shape or not torch.isfinite(value).all():
                    raise ValueError(f"Window {index}: invalid {key}")
            valid = sample["la_valid"].squeeze(-1)
            if sample["la_targets"][~valid].count_nonzero():
                raise ValueError("Nonzero LA padding")
            if index == len(dataset) - 1:
                if valid.sum() != 1 or (~sample["action_is_pad"]).sum() != 2 * 20:
                    raise ValueError("Final window must have one LA transition and two EEF actions")
            print(f"epoch={epoch} window={index} valid_la_steps={valid.sum().item()}")
    dataset.set_epoch(0)


def validate_resume_config(saved, cfg):
    # Optimizer state restores its own parameter groups. Silently changing a live
    # LR/loss/normalization setting would make config.yaml misdescribe the run.
    training_keys = (
        "batch_size", "num_epochs", "max_steps", "lr_schedule_total_optimizer_steps",
        "gradient_accumulation_steps", "learning_rate", "lr_min_ratio", "lr_scheduler",
        "adam_betas", "weight_decay", "max_grad_norm", "action_lr", "video_lr",
        "lambda_video", "lambda_action", "mixed_precision", "zero_stage",
        "min_timestep_boundary", "max_timestep_boundary",
    )
    reader_keys = (
        "action_mode", "unify_action", "unify_action_map", "unify_state_map", "normalize_mode",
        "num_frames", "video_stride", "window_stride", "camera_layout", "height", "width",
        "multiview", "split", "variant", "color_jitter",
    )
    keys = ["la", "downstream", "project.seed", "model.freeze"]
    keys += [f"training.{key}" for key in training_keys]
    keys += [f"dataloader.{key}" for key in reader_keys]
    keys += [f"model.architecture.{key}" for key in cfg.model.architecture]
    # Older caches omitted the step. Resume still requires the exact label manifest.
    if cfg.la.get("teacher_step") is None and saved.la.get("teacher_step") is not None:
        cfg.la.teacher_step = saved.la.teacher_step
    changed = [key for key in keys if OmegaConf.select(saved, key) != OmegaConf.select(cfg, key)]
    if changed:
        raise ValueError("Resume configuration differs: " + ", ".join(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--check-data", action="store_true")
    mode.add_argument("--check-data-all", action="store_true",
                      help="CPU: all cache headers/receipts, raw numeric trajectories and 750 windows")
    mode.add_argument("--check-model", action="store_true",
                      help="CPU: P2 masks/loss, model shapes, real batch flow and resume guards")
    mode.add_argument("--check-architecture", action="store_true",
                      help="CPU: P2 tokens/masks/loss and LA4096 branch shapes; video cache is not required")
    parser.add_argument("--smoke", action="store_true", help="3 updates, save full state at update 2")
    parser.add_argument("--resume", type=Path, help="Checkpoint run directory with full training state")
    args = parser.parse_args()
    cfg = configuration(args.smoke, allow_missing_video=args.inspect or args.check_architecture)
    if args.inspect:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    if args.check_model or args.check_architecture:
        from check_model import check_model
        check_model(cfg, validate_resume_config, data_checks=not args.check_architecture)
        return
    dataset = RoboTwinDataset(cfg)
    if len(dataset) != WINDOWS or dataset.signature != cfg.la.data_identity.alignment_video:
        raise ValueError("Dataset disagrees with the bound cache identities")
    if args.check_data:
        check_windows(dataset)
        return
    if args.check_data_all:
        from check_data import check_all
        check_all(dataset, cfg)
        return
    if int(os.environ["WORLD_SIZE"]) != cfg.downstream.gpus or not torch.cuda.is_available():
        raise RuntimeError("RoboTwin SFT requires the configured CUDA workers")
    if args.resume:
        saved = OmegaConf.load(args.resume / "config.yaml")
        validate_resume_config(saved, cfg)
        cfg.training.finetune_ckpt_path = None
        cfg.training.resume_ckpt_path = str(args.resume.resolve())
    spec = importlib.util.spec_from_file_location("openwam_launcher", MAIN / "scripts/train.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    seed_everything(cfg.project.seed, rank=int(os.environ["RANK"]))
    trainer = RoboTwinTrainer(cfg, launcher._build_accelerator(cfg), dataset)
    trainer.train()


if __name__ == "__main__":
    main()
