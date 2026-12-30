"""CPU regression for VLABench three-stream P2 causal attention."""
from pathlib import Path

import numpy as np
import torch
from unittest.mock import patch

from contract import CAMERAS
from dataset import LabelCache
from types import SimpleNamespace
from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from model import LAYOUT, NativeLAArchitecture, VLABenchP2
from openwam.model.action_backbone.scheduler import ActionScheduler
from openwam.model.latent_action.concat4096 import joint_mask
from openwam.model.latent_action.faas82_la4096 import noise_teacher, la_objective
from openwam.model.latent_action.objective import LatentObjective
from openwam.model.latent_action.per_view import PerViewHeads


def check_schedules():
    from train import configuration

    # The schedule only needs a window count, independent of the label payload.
    with patch("train.read_json", return_value={"plan_sha256": "test"}), patch("train.velocity_objective"):
        args = (range(10), SimpleNamespace(signature="test"), {}, Path("."))
        default = configuration(*args)
        single = configuration(*args, recipe="4gpu-6000")
    for cfg, nodes, gpus, batch in ((default, 2, 14, 14), (single, 1, 4, 49)):
        t, d = cfg.training, cfg.downstream
        assert (d.nodes, d.gpus, t.batch_size) == (nodes, gpus, batch)
        assert gpus * batch * t.gradient_accumulation_steps == d.global_batch == 196
        assert t.max_steps == t.lr_schedule_total_optimizer_steps == d.optimizer_steps == 6000
        assert d.warmup_steps == 300 and d.sample_presentations == 196 * 6000
        assert cfg.project.wandb.run_name == f"vlabench-p2-{gpus}gpu-bs196-step6000"
    print("PASS VLABench 14-GPU and 4-GPU schedules, batch 196, 6000 updates, 300 warmup")


def main():
    check_schedules()
    cache = object.__new__(LabelCache)
    def labels(episode, camera):
        time = np.arange(32, dtype=np.float32) + 100 * CAMERAS.index(camera)
        return np.broadcast_to(time[:, None, None], (32, 7, 1024))
    cache.array = labels
    sched = ActionScheduler()
    sched.set_timesteps(1000, training=True)
    obj = LatentObjective("velocity", [1., 2., 3.], [2., 3., 4.])
    for offset in (0, 28, 32):
        raw, flag = cache.window(0, offset, 32 - offset)
        raw = raw[None]
        with patch.object(NativeLAArchitecture, "compute_loss", side_effect=lambda **kw: kw) as native:
            inputs = VLABenchP2().compute_loss(la_targets=raw, la_valid=flag[None])
            native.assert_called_once()
        valid = inputs["la_valid"]
        assert raw.shape == (1, 32, 21504) and valid.shape == (1, 32, 3, 2)
        assert valid[..., 0].sum() == 3 * (32 - offset)
        assert torch.equal(valid[..., 0], valid[..., 1]) and not raw[:, 32-offset:].any()
        if offset < 32:
            torch.testing.assert_close(raw[0, 0, ::7168], torch.tensor([offset, 100+offset, 200+offset]).float())
        noisy, _, ids, velocity, supervised, present = noise_teacher(raw, valid, sched, "cpu", torch.float32, obj, LAYOUT)
        clean = obj.standardize(raw).masked_fill(~present.repeat_interleave(7168, -1), 0)
        torch.testing.assert_close(noisy, clean + sched.sigmas[ids].view(-1, 1, 1)*velocity, rtol=2e-5, atol=1e-5)
        loss, _ = la_objective(velocity, velocity, supervised, ids, sched)
        assert loss.item() == 0
        video_mask = torch.ones(3, 3, dtype=torch.bool).tril()
        driver = DualSystemMoTDriver.__new__(DualSystemMoTDriver)
        driver.attention_mask_mode = "action_sees_video"
        driver.vb = SimpleNamespace(build_video_to_video_mask=lambda **kwargs: video_mask)
        base = driver._build_attention_mask(3, 32, 1, device="cpu")
        mask = joint_mask(base, 3, 32, present.flatten(1, 2).unsqueeze(-1),
                          modality_causal=LAYOUT.modality_causal)[0, 0]
        expected = torch.ones_like(mask)
        expected[:3, :3] = video_mask
        expected[:3, 3:] = False
        expected[3:99, 99:] = False
        expected[:, 3:99] &= present.flatten()
        torch.testing.assert_close(mask, expected)
    with torch.device("meta"):
        heads = PerViewHeads(4096, LAYOUT)
        h = heads.encode(torch.empty(1,32,21504), torch.ones(1,32,3,dtype=torch.bool))
        assert h.shape == (1,96,4096) and heads.decode(h).shape == (1,32,21504)
    def corrupt(episode, camera):
        data = labels(episode, camera).copy()
        if camera == CAMERAS[1]:
            data[28, 0, 0] = np.nan
        return data
    cache.array = corrupt
    try:
        cache.window(7, 28, 4)
    except ValueError as exc:
        assert "episode=7 camera=wrist_image offset=28" in str(exc)
    else:
        raise AssertionError("Corrupt teacher label was accepted")
    print("PASS camera/time alignment, full/short/terminal masks, velocity, P2 modality-causal visibility, 96-token heads and corrupt label")


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    main()
