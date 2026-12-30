"""Train on the original LIBERO windows with OpenWAM's per-view P2 LA stream."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from omegaconf import OmegaConf

from openwam.model.latent_action.libero_p2 import LAYOUT, METHOD, WIDTH, LiberoP2, velocity_objective
from openwam.model.latent_action.normalization import SCHEMA
from openwam.train.utils.seeding import seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "adapter"))
import entry
import trainer as libero_trainer


def configuration():
    # Keep ten epochs; batch 256 gives 10,690 updates with 535 warmup updates.
    nodes = int(os.environ.get("LIBERO_NODES", "1"))
    if nodes not in (1, 2):
        raise ValueError("LIBERO supports 1 or 2 nodes, each with 8 GPUs")
    world = nodes * 8
    cfg = entry.configuration(per_device=16, peak_lr=1e-4, min_ratio=0.01)
    cfg.training.batch_size = 256 // world
    cfg.downstream.update(dict(method=METHOD, nodes=nodes, gpus=world, global_batch=256, optimizer_steps=10690))
    cfg.project.wandb.run_name = "libero-clean50k-perview4096-p2-velocity-bs256"
    cfg.inference.update(dict(num_frames=33, video_num_frames=9, denoise_steps=20,
                              height=384, width=320, denoise_mode="sync"))
    stats = json.loads(Path(os.environ["LIBERO_LA_STATS"]).read_bytes())
    alignment = Path(os.environ["LIBERO_LA_ALIGNMENT"]).read_bytes()
    if hashlib.sha256(alignment).hexdigest() != stats["alignment_sha256"]:
        raise ValueError("Teacher statistics were fitted on a different LIBERO alignment")
    cfg.la.update(dict(tokens=64, steps=32, cameras=list(LAYOUT.cameras), expert_dim=WIDTH,
                       token_layout="per_view", attention_mode="modality_causal",
                       prediction_type="velocity", normalization=SCHEMA, stats=stats))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Run checkpoint directory with full training state")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    cfg = configuration()
    if args.inspect:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    if not args.check_data and int(os.environ["WORLD_SIZE"]) != cfg.downstream.gpus:
        raise ValueError(f"This LIBERO recipe requires {cfg.downstream.gpus} GPU processes")
    dataset = entry.data(cfg)
    cfg.la.teacher_step = dataset.labels.teacher_step
    cfg.la.data_identity = dict(alignment_video=dataset.signature, labels=dataset.labels.signature)
    objective = velocity_objective(cfg.la)
    if args.check_data:
        for i in (0, len(dataset)//2, len(dataset)-1):
            row = dataset[i]
            print(i, {k:list(v.shape) for k,v in row.items() if hasattr(v,"shape")})
        return
    if args.resume:
        saved = OmegaConf.load(args.resume / "config.yaml")
        if (saved.downstream != cfg.downstream or saved.la != cfg.la
                or saved.project.seed != cfg.project.seed or saved.training.batch_size != cfg.training.batch_size):
            raise ValueError("LIBERO resume requires the same layout, labels, recipe and sampler")
        cfg.training.finetune_ckpt_path = None
        cfg.training.resume_ckpt_path = str(args.resume.resolve())

    spec = importlib.util.spec_from_file_location("openwam_launcher", entry.MAIN / "scripts/train.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    seed_everything(cfg.project.seed, rank=int(os.environ["RANK"]))
    accelerator = launcher._build_accelerator(cfg)
    # The legacy constructor attaches its model after loading the foundation,
    # before DeepSpeed prepares parameters and restores any full training state.
    with patch.object(libero_trainer, "LiberoLA", LiberoP2):
        trainer = libero_trainer.LiberoTrainer(cfg, accelerator, dataset)
    trainer.architecture.la_objective = objective
    trainer.train()


if __name__ == "__main__":
    main()
