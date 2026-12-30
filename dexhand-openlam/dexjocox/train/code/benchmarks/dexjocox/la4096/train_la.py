"""Extend the current FAAS82 entry and official trainer, without importing OW20."""
import json,os,runpy,sys,math
from pathlib import Path
ROOT=Path(os.environ["DEXJOCO_BASE_ROOT"])
sys.path.insert(0,str(ROOT/'scripts'))
import train_dexjoco as baseline
import torch
from openwam.model.latent_action.layout import ViewLayout
from la_model import install
from la_data import LabelCache
from topology import check_recipe_batch
from ablation_config import derive_fields
from policy_config import checkpoint_objective, validate_policy_config
from openwam.dataloader.registry import register_dataset
from openwam.train import openwam_trainer as trainer

@register_dataset('dexjocox_faas82_la4096')
class LADataset(baseline.DexJoCoXDataset):
    allow_receipts = False

    def __init__(self,reader):
        super().__init__(reader)
        if reader.dim!=82 or self.feature_cache is None:
            raise ValueError('LA requires current FAAS82 and completed baseline feature cache')
        self.labels=LabelCache(os.environ['DEXJOCO_LA_LABELS'], reader,
                               allow_receipts=self.allow_receipts)
    def __getitem__(self,index):
        sample=super().__getitem__(index)
        row,start=self.reader.locate(index)
        targets,valid=self.labels.get(row,start)
        sample['la_targets']=torch.from_numpy(targets)
        sample['la_valid']=torch.from_numpy(valid)
        return sample

@register_dataset("dexjocox_faas82_la4096_clean50k")
class CleanLADataset(LADataset):
    allow_receipts = True


# Resume restores DeepSpeed state later, after optimizer construction; add the
# LA skeleton now so its parameters are present in the optimizer/state layout.
from openwam.train.utils import ckpt_model_loader as loader
original_build=loader.build_architecture_from_ckpt_dir
def validate_la_run(cfg):
    check_recipe_batch(cfg, int(os.environ["WORLD_SIZE"]))
    if cfg.training.get("resume_ckpt_path") and (
            not cfg.training.get("use_seedable_sampler") or cfg.project.get("seed") is None):
        raise ValueError("Reproducible resume requires use_seedable_sampler=true and a project seed")
    return validate_policy_config(cfg)


def build(ckpt_dir, *, weights_required, override_cfg=None):
    if not weights_required:
        from omegaconf import OmegaConf
        saved = OmegaConf.load(Path(ckpt_dir) / "config.yaml")
        validate_la_run(saved)
    result = original_build(ckpt_dir, weights_required=weights_required, override_cfg=override_cfg)
    _, architecture, _ = result
    if not weights_required:
        from la_model import FAAS82WithLA
        architecture.__class__ = FAAS82WithLA
        architecture.attach_la(saved.la.loss_weight, saved.la.hidden_dim, ViewLayout.from_config(saved.la))
    return result


loader.build_architecture_from_ckpt_dir=build
original_init=trainer.OpenWAMTrainer.__init__
def initialize(self, cfg, accelerator=None, dataset=None):
    from omegaconf import OmegaConf
    self.count_optimizer_updates = True
    derive_fields(cfg)
    self._dex_plan = validate_la_run(cfg)
    layout = ViewLayout.from_config(cfg.la)
    dataset.labels.select_layout(layout)
    fields = ("noise_space_dim",) if layout.separate_tokens else ("concat_input_dim", "noise_space_dim")
    for field in fields:
        OmegaConf.update(cfg, f"la.{field}", layout.dim, force_add=True)
    if not (cfg.training.finetune_ckpt_path or cfg.training.resume_ckpt_path):
        raise ValueError('LA entry requires foundation warm-start or an LA resume checkpoint')
    if cfg.training.resume_ckpt_path:
        saved = OmegaConf.load(Path(cfg.training.resume_ckpt_path) / "config.yaml")
        if ViewLayout.from_config(saved.la) != layout:
            raise ValueError("Cannot resume across LA camera layouts")
        if saved.la.hidden_dim != cfg.la.hidden_dim:
            raise ValueError("Cannot resume across different LA hidden widths")
        if saved.la.loss_weight != cfg.la.loss_weight:
            raise ValueError("Cannot resume across different LA loss weights")
        if saved.la.get("prediction_type", "velocity") != cfg.la.get("prediction_type", "velocity"):
            raise ValueError("Cannot resume across different LA prediction targets")
        if saved.la.get("normalization", "none") != cfg.la.get("normalization", "none"):
            raise ValueError("Cannot resume across different LA normalization modes")
        if saved.project.seed != cfg.project.seed:
            raise ValueError(f"Resume seed {cfg.project.seed} differs from the original seed {saved.project.seed}")
        if saved.training.batch_size != cfg.training.batch_size:
            raise ValueError("Resume batch differs from the saved run")
        previous = OmegaConf.select(saved, "provenance.la_manifest_sha256")
        if (previous is not None or dataset.allow_receipts) and previous != dataset.labels.signature:
            raise ValueError("Resume label manifest differs from the saved run")
    signature = dataset.labels.signature
    teacher = dataset.labels.teacher
    cfg.la.teacher = f"{teacher['tier']}-step{teacher['step']}"
    OmegaConf.update(cfg, "provenance.la_manifest_sha256", signature, force_add=True)
    if cfg.la.get("normalization") == "train_moments_v1":
        from label_stats import stats_path, validate
        path = stats_path()
        if not path.is_file() and os.environ.get("OPENWAM_LA_FROZEN_STATS"):
            path = Path(os.environ["OPENWAM_LA_FROZEN_STATS"])
        record = json.loads(path.read_text())
        validate(record, signature, layout)
        if cfg.training.resume_ckpt_path and OmegaConf.select(saved, "provenance.la_normalization") != record:
            raise ValueError("Cannot resume with different LA normalization")
        OmegaConf.update(cfg, "provenance.la_normalization", record, force_add=True)
    install(weight=cfg.la.loss_weight, hidden_dim=cfg.la.hidden_dim, layout=layout)
    original_init(self, cfg, accelerator=accelerator, dataset=dataset)
    self.architecture.la_objective = checkpoint_objective(cfg)
    if not hasattr(self.architecture,'la_backbone'):raise ValueError('LA branch missing')
trainer.OpenWAMTrainer.__init__=initialize

original_compute=trainer.OpenWAMTrainer.compute_loss
# Keep the existing trainer, action/video preprocessing and loop. Only append labels.
def compute(self, batch, *, la_batch=None):
    batch=batch if isinstance(batch,list) else [batch]
    inputs=self.architecture.prepare_inputs(batch)
    if la_batch is None:
        la_targets = torch.stack([s['la_targets'] for s in batch])
        la_valid = torch.stack([s['la_valid'] for s in batch])
    else:
        la_targets, la_valid = la_batch
    result=self.architecture.compute_loss(**inputs,
        la_targets=la_targets, la_valid=la_valid,
        lambda_video=self.lambda_video,lambda_action=self.lambda_action,
        lambda_la=float(self.cfg.la.loss_weight))
    return {'total':result['loss'],'video':result['loss_video'],'action':result['loss_action'],
            'noise_bins':result['la_noise_bins'],'la':result['loss_la'],'la_weighted':result['loss_la_weighted']}
trainer.OpenWAMTrainer.compute_loss=compute

def reduce(accelerator,losses,grad_norm):
    names=('total','video','action','la','la_weighted')
    device=losses['total'].device
    vals=[torch.as_tensor(losses[n],device=device).detach().float().reshape(()) for n in names]
    vals.append(torch.as_tensor(grad_norm,device=device).detach().float().reshape(()))
    packed=torch.cat((torch.stack(vals), losses["noise_bins"]))[None,:]
    if accelerator is not None and accelerator.num_processes>1:
        packed=accelerator.gather(packed)
    values=packed.mean(0).cpu().tolist() # One existing metrics collective, no extra CUDA synchronize.
    if not all(math.isfinite(x) for x in values):raise FloatingPointError('Non-finite LA training metrics')
    metrics = dict(zip([f'loss_{n}' for n in names]+['grad_norm'],values[:6]))
    for i, band in enumerate(("low", "mid", "high")):
        if values[9+i] > 0:
            metrics["la_mse_sigma_" + band] = values[6+i] / values[9+i]
    return metrics
trainer.reduce_step_metrics=reduce
original_log=trainer.OpenWAMTrainer.log_step

def log(self,**kwargs):
    original_log(self,**kwargs)
    if self.accelerator.is_main_process:
        row={k:kwargs[k] for k in ('global_step','opt_step','epoch','lr','steps_per_sec')}
        row.update(kwargs['metrics'])
        path=Path(os.environ['OPENWAM_RUN_ROOT'])/'la_metrics.jsonl'
        with path.open('a') as f:f.write(json.dumps(row)+'\n')
trainer.OpenWAMTrainer.log_step=log
# Two endpoint snapshots only in the smoke run; no per-step parameter copies.
original_accelerate=trainer.OpenWAMTrainer.prepare_accelerate
def accelerate(self,*args,**kwargs):
    config = self.accelerator.dataloader_config
    config.use_seedable_sampler = self.cfg.training.use_seedable_sampler
    config.data_seed = self._run_seed
    result=original_accelerate(self,*args,**kwargs)
    if os.environ.get('DEXJOCO_LA_SMOKE')=='1' and self.accelerator.is_main_process:
        model=self.accelerator.unwrap_model(self.architecture)
        self._la_initial_weight=model.la_backbone.concat_heads.probe_weight[:8].detach().cpu().clone()
    return result
trainer.OpenWAMTrainer.prepare_accelerate=accelerate
original_train=trainer.OpenWAMTrainer.train
def train(self,*args,**kwargs):
    result=original_train(self,*args,**kwargs)
    if self.accelerator.is_main_process:
        run=Path(os.environ['OPENWAM_RUN_ROOT'])
        payload=dict(passed=True,world_size=self.accelerator.num_processes,
            batch_per_gpu=int(self.cfg.training.batch_size),
            gradient_accumulation_steps=int(self.cfg.training.gradient_accumulation_steps))
        payload.update(ablation_id=self.cfg.downstream.get('ablation_id'),
            max_steps=self.cfg.training.max_steps, num_epochs=self.cfg.training.num_epochs,
            optimizer_steps=self._dex_plan['optimizer_steps'],
            global_batch_size=self.accelerator.num_processes * int(self.cfg.training.batch_size)
                * int(self.cfg.training.gradient_accumulation_steps),
            la_width=int(self.cfg.la.hidden_dim), attention_mode=self.cfg.la.attention_mode,
            la_loss_weight=float(self.cfg.la.loss_weight))
        if hasattr(self,'_la_initial_weight'):
            model=self.accelerator.unwrap_model(self.architecture)
            current=model.la_backbone.concat_heads.probe_weight[:8].detach().cpu()
            payload['optimizer_updated']=bool(torch.any(current!=self._la_initial_weight))
            payload['weight_max_change']=float((current.float()-self._la_initial_weight.float()).abs().max())
            if not payload['optimizer_updated']:raise RuntimeError('LA smoke completed without an LA input-weight update')
        (run/'training-complete.json').write_text(json.dumps(payload,indent=2))
    return result
trainer.OpenWAMTrainer.train=train

def main():
    import packed_faas82

    packed_faas82.install(trainer.OpenWAMTrainer)
    runpy.run_path(str(baseline.CODE / "scripts/train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
