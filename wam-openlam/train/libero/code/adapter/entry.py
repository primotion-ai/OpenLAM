"""LIBERO assembly. Training, attention, flow loss and checkpointing live in Openlam."""
import json
import math
import os
from pathlib import Path

from omegaconf import OmegaConf

MAIN = Path(os.environ["OPENWAM_MAIN"]).resolve()
CONFIG = Path(__file__).resolve().parents[1] / "config"
RECIPE = json.loads((CONFIG / "recipe.json").read_text())


def configuration(per_device, peak_lr, min_ratio):
    r = RECIPE["runtime"]
    reader = OmegaConf.load(MAIN / "configs/dataloader/libero.yaml")
    reader.dataset_dir = os.environ["LIBERO_DATA_ROOT"]
    base = OmegaConf.load(MAIN / "presets/downstream/post-training.yaml")
    base.dataloader = reader
    base.downstream = dict(benchmark="libero", method="libero_per_view_p2_velocity", nodes=2, gpus=16,
                           warmup_steps=math.ceil(r["warmup"] * r["micro_batch_per_device"] / per_device), initial_lr=r["initial_lr"], validate_every=0)
    base.la = dict(tokens=64, native_dim=14336, expert_dim=4096, joint_attention_dim=3072,
                   loss_weight=RECIPE["objective"]["la"], teacher_step=None,
                   teacher_cache=os.environ["LIBERO_TEACHER_CACHE"], video_cache=os.environ["LIBERO_VIDEO_CACHE"])
    t = base.training
    t.num_epochs = 10
    t.max_steps = math.ceil(RECIPE["data"]["train_windows"] / (16 * per_device)) * t.num_epochs
    t.batch_size = per_device
    t.gradient_accumulation_steps = r["gradient_accumulation_steps"]
    t.lr_schedule_total_optimizer_steps = t.max_steps
    t.learning_rate, t.lr_min_ratio = peak_lr, min_ratio
    t.save_steps, t.dataset_num_workers = r["save_every"], r["workers"]
    t.use_gradient_checkpointing, t.gradient_checkpointing_layers = True, r["gradient_checkpointing_layers"]
    t.initialize_model_on_cpu = True
    t.lambda_video, t.lambda_action = RECIPE["objective"]["video"], RECIPE["objective"]["action"]
    base.project.seed = r["seed"]
    if (t.max_steps, t.batch_size, t.gradient_accumulation_steps, base.la.loss_weight) != (10690, 16, 1, 0.1):
        raise ValueError("Original LIBERO recipe changed; review the adapter")
    if math.ceil(RECIPE["data"]["train_windows"] / (16 * per_device)) * t.num_epochs != t.max_steps:
        raise ValueError("Epoch and update counts disagree")
    return base


def data(cfg):
    from clean_dataset import CleanDataset
    from libero_sft import reader_config

    original = reader_config()
    expected = OmegaConf.to_container(cfg.dataloader, resolve=True)
    expected.pop("type")
    if original != expected:
        raise ValueError("LIBERO cache producer and main reader configurations differ")
    return CleanDataset(cfg)


