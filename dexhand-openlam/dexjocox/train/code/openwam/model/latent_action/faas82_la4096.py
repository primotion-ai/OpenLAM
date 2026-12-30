"""Add a fixed-teacher LA stream to the existing DexJoCo-X FAAS82 architecture.

The existing BaseWAMArchitecture computes video/action noise and losses unchanged.
Only the joint forward gains a third stream and a separately weighted LA loss.
"""
import copy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
from openwam.model.kernels.attention import sdpa

from openwam.model.action_backbone.separate_action_dit import ActionDiT
from .layout import ViewLayout
from .per_view import PerViewHeads
from .objective import LatentObjective
from .concat4096 import CAMERAS, HIDDEN, LA_DIM, STEPS as LA_TOKENS, VIEW, ConcatHeads, joint_mask


def make_la_branch(action, hidden_dim=HIDDEN, layout=ViewLayout()):
    if (action.num_heads, action.head_dim, action.num_layers, action.variant) != (24, 128, 30, "joint_self_attn"):
        raise ValueError("Expected the foundation's 30-layer joint attention, 24 heads x 128")
    max_len = action.max_action_len
    if layout.separate_tokens:
        max_len = max(max_len, LA_TOKENS * layout.count)
    branch = ActionDiT(
        action_dim=hidden_dim, dim=hidden_dim, ffn_dim=4 * hidden_dim, num_heads=action.num_heads,
        num_layers=action.num_layers, video_dim=3072, bridge_layers=action.bridge_layers,
        variant=action.variant, attn_head_dim=action.head_dim, text_dim=action.text_dim,
        freq_dim=action.freq_dim, max_action_len=max_len, shift_action=action.shift_action,
    )
    branch.action_encoder = nn.Identity()
    branch.action_decoder = nn.Identity()
    branch.concat_heads = (PerViewHeads if layout.separate_tokens else ConcatHeads)(hidden_dim, layout)
    branch.scheduler = copy.deepcopy(action.scheduler)
    reference = next(action.parameters())
    return branch.to(device=reference.device, dtype=reference.dtype)


def noise_teacher(targets,valid,scheduler,device,dtype,objective=None,layout=ViewLayout()):
    """Add noise in the frozen teacher space before the input projection."""
    if targets.ndim!=3 or targets.shape[1:]!=(LA_TOKENS,layout.dim):
        raise ValueError(f"Expected fixed posterior means [B,{LA_TOKENS},{layout.dim}]")
    x0 = objective is not None and objective.prediction_type == "x0"
    if objective is not None and objective.standardized:
        if len(objective.mean) != layout.count:
            raise ValueError("LA normalization and configured camera count differ")
        clean = objective.standardize(targets.detach().to(device=device))
    else:
        clean = targets.detach().to(device=device, dtype=dtype)
    if valid.shape != (*clean.shape[:2], layout.count, 2):
        raise ValueError("LA mask must be [B,steps,views,2] (camera availability, supervision)")
    camera_valid, supervised = valid.to(device=device, dtype=torch.bool).unbind(-1)
    present = camera_valid.repeat_interleave(VIEW, dim=-1)
    clean = clean.masked_fill(~present, 0)
    ids=torch.randint(0,len(scheduler.timesteps),(clean.shape[0],))
    times=scheduler.timesteps[ids].to(device=device,dtype=dtype)
    sigma=scheduler.sigmas[ids].to(device=device,dtype=clean.dtype).reshape(-1,1,1)
    noise=torch.randn_like(clean).masked_fill(~present,0)
    target = clean if x0 else scheduler.training_target(clean, noise)
    noisy = scheduler.add_noise(clean, noise, sigma).to(dtype)
    return noisy, times, ids, target, supervised, camera_valid


def la_objective(prediction, target, supervised, ids, scheduler):
    # Same per-sample mean and timestep weighting as OpenWAM. Reduce each
    # camera first so the compact camera mask also serves the diagnostics.
    camera_mse = (prediction.float() - target.float()).square().unflatten(-1, (supervised.shape[-1], VIEW)).mean(-1)
    counts = supervised.sum((1, 2))
    per_sample = camera_mse.masked_fill(~supervised, 0).sum((1, 2)) / counts.clamp_min(1)
    weights = scheduler.training_weight(ids).to(per_sample)
    sigma = scheduler.sigmas[ids].to(per_sample)
    group = torch.stack((sigma < 1/3, (sigma >= 1/3) & (sigma < 2/3), sigma >= 2/3))
    group = group & (counts > 0)
    bins = torch.cat(((per_sample.detach() * group).sum(-1), group.sum(-1)))
    return (per_sample * weights).mean(), bins


class NativeLAArchitecture(DualSystemSelfAttnArchitecture):
    @property
    def backbones(self):
        result=super().backbones
        if hasattr(self,'la_backbone'):
            result['la_backbone']=self.la_backbone
        return result

    def attach_la(self,weight=0.1,hidden_dim=HIDDEN,layout=ViewLayout()):
        video = self.video_backbone
        if (video.dim, video.num_heads, video.head_dim, video.num_layers) != (3072, 24, 128, 30):
            raise ValueError("Unexpected joint video Q/K/V geometry")
        if not hasattr(self,'la_backbone'):
            self.la_backbone=make_la_branch(self.action_backbone, hidden_dim, layout)
        self.la_loss_weight=float(weight)
        self.la_objective = LatentObjective()

    def compute_loss(self,*,la_targets,la_valid,lambda_la=None,**inputs):
        if '_pending_la' in self.__dict__:
            raise RuntimeError('Reentrant LA loss computation is not supported')
        self.__dict__['_pending_la']=(la_targets,la_valid)
        try:
            # Preserve the current82D video/action timestep, noise, masking and loss code.
            result=super().compute_loss(keep_action_tokens=True, **inputs)
            raw=self.__dict__['_computed_la_loss']
            weight=self.la_loss_weight if lambda_la is None else float(lambda_la)
            result['loss']=result['loss']+weight*raw
            result.update(la_noise_bins=self.__dict__["_la_noise_bins"],loss_la=raw.detach(),loss_la_weighted=(weight*raw).detach())
            return result
        finally:
            self.__dict__.pop('_pending_la',None)
            self.__dict__.pop('_computed_la_loss',None)
            self.__dict__.pop('_la_noise_bins',None)

    def forward(self,noisy_actions,action_timestep,*,noisy_la=None,la_timestep=None,la_camera_valid=None,
                proprio=None,use_gradient_checkpointing=False,use_gradient_checkpointing_offload=False,**inputs):
        pending=self.__dict__.get('_pending_la')
        if pending is not None:
            noisy_la,la_timestep,la_ids,la_target,la_valid,la_camera_valid=noise_teacher(
                *pending,self.la_backbone.scheduler,self.device,self.dtype,self.la_objective,self.la_backbone.concat_heads.layout)
        if noisy_la is None or la_timestep is None or la_camera_valid is None:
            raise ValueError('LA inference requires its own noise and diffusion timestep')
        if (noisy_actions.shape[1:] != (LA_TOKENS, self.action_backbone.action_dim)
                or noisy_la.shape[1:] != (LA_TOKENS, self.la_backbone.concat_heads.layout.dim)):
            raise ValueError("Action or LA tensor disagrees with the configured heads")
        if use_gradient_checkpointing_offload:
            raise ValueError('CPU activation offload is not validated for this LA extension')
        vb,ab,lb=self.video_backbone,self.action_backbone,self.la_backbone
        inputs=self._append_proprio_context_token(dict(inputs),proprio)
        context=inputs.get('context');cm=inputs.get('context_mask')
        if cm is None and inputs.get('seq_lens') is not None:
            cm=torch.arange(context.shape[1],device=context.device)[None,:]<inputs['seq_lens'][:,None]
        inputs.setdefault('force_per_token_t_mod',True)
        inputs.setdefault('zero_clean_prefix_t_mod',True)
        vs=vb.prepare(use_gradient_checkpointing=False,use_gradient_checkpointing_offload=False,**inputs)
        ast=ab.prepare_state(noisy_actions,action_timestep,context=context,context_mask=cm)
        ls=lb.prepare_state(lb.concat_heads.encode(noisy_la, la_camera_valid),la_timestep,context=context,context_mask=cm)
        sv=vs.hidden_states.shape[1];sa=ast.payload.x_action.shape[1];sl=ls.payload.x_action.shape[1]
        tpf=self._mot_driver._video_tokens_per_frame(vs)
        base=self._mot_driver._build_attention_mask(s_video=sv,s_action=sa,video_tokens_per_frame=tpf,device=vs.hidden_states.device)
        if lb.concat_heads.layout.separate_tokens:
            # The three views describe the same transition and share its temporal RoPE position.
            ls.payload.action_freqs = ls.payload.action_freqs[:LA_TOKENS].repeat_interleave(
                lb.concat_heads.layout.count, dim=0
            )
            key_valid = la_camera_valid.flatten(1, 2).unsqueeze(-1)
        else:
            key_valid = la_camera_valid
        layout = lb.concat_heads.layout
        mask = joint_mask(base, sv, sa, key_valid, modality_causal=layout.modality_causal,
                          full_mutual=layout.full_mutual, video_la_mutual=layout.video_la_mutual)
        for layer in range(vb.num_layers):
            def step(xv,xl,xa,layer=layer,vs=vs,ls=ls,ast=ast):
                vv,ll,aa=copy.copy(vs),copy.copy(ls),copy.copy(ast)
                ll.payload,aa.payload=copy.copy(ls.payload),copy.copy(ast.payload)
                vv.hidden_states=xv;ll.payload.x_action=xl;aa.payload.x_action=xa
                qv,kv,vv_,pv=vb.pre_attn_at_layer(layer,vv)
                ql,kl,vl,pl=lb.pre_attn_at_layer(layer,ll)
                qa,ka,va,pa=ab.pre_attn_at_layer(layer,aa)
                q,k,v=[torch.cat(parts,dim=1) for parts in ((qv,ql,qa),(kv,kl,ka),(vv_,vl,va))]
                def heads(x):return x.reshape(x.shape[0],x.shape[1],ab.num_heads,-1).transpose(1,2)
                out=sdpa(heads(q),heads(k),heads(v),attn_mask=mask).transpose(1,2).reshape(q.shape)
                ov,ol,oa=out.split((sv,sl,sa),dim=1)
                vv=vb.post_attn_at_layer(layer,vv,ov.contiguous(),pv)
                ll=lb.post_attn_at_layer(layer,ll,ol.contiguous(),pl)
                aa=ab.post_attn_at_layer(layer,aa,oa.contiguous(),pa)
                return vv.hidden_states,ll.payload.x_action,aa.payload.x_action
            args=(vs.hidden_states,ls.payload.x_action,ast.payload.x_action)
            limit=getattr(self,'_gradient_checkpointing_layers',None)
            values=checkpoint(step,*args,use_reentrant=False) if use_gradient_checkpointing and self.training and (limit is None or layer<limit) else step(*args)
            vs,ls,ast=copy.copy(vs),copy.copy(ls),copy.copy(ast)
            ls.payload,ast.payload=copy.copy(ls.payload),copy.copy(ast.payload)
            vs.hidden_states,ls.payload.x_action,ast.payload.x_action=values
        vp,ap,lp=vb.finalize(vs),ab.extract_prediction(ast),lb.concat_heads.decode(lb.extract_prediction(ls))
        if pending is not None:
            raw, bins = la_objective(lp, la_target, la_valid, la_ids, lb.scheduler)
            self.__dict__['_computed_la_loss'] = raw
            self.__dict__['_la_noise_bins'] = bins
            return vp,ap
        return vp,ap,lp

    def generate(self,*args,**kwargs):
        raise RuntimeError('LA checkpoints require a three-stream sampler; the baseline policy server is not compatible')


class FAAS82WithLA(NativeLAArchitecture):
    def attach_la(self, weight=0.1, hidden_dim=HIDDEN, layout=ViewLayout()):
        if self.action_backbone.action_dim != 82:
            raise ValueError("DexJoCo-X FAAS82 requires 82 action coordinates")
        super().attach_la(weight, hidden_dim, layout)


def check_linear_heads(handle, hidden_dim=HIDDEN, layout=ViewLayout()):
    keys = set(handle.keys())
    if layout.separate_tokens:
        shapes = [(f"encoders.{i}", (hidden_dim, VIEW)) for i in range(layout.count)]
        shapes += [(f"decoders.{i}", (VIEW, hidden_dim)) for i in range(layout.count)]
    else:
        shapes = [("encoder", (hidden_dim, layout.dim)), ("decoder", (layout.dim, hidden_dim))]
    for head, shape in shapes:
        key = f"la_backbone.concat_heads.{head}.weight"
        if key not in keys or tuple(handle.get_slice(key).get_shape()) != shape:
            raise ValueError(f"Expected a single Linear LA {head} with weight shape {shape}")


def install(weight=0.1, hidden_dim=HIDDEN, layout=ViewLayout()):
    """Attach LA after the existing strict FAAS82 warm-start; support strict reload."""
    cls=DualSystemSelfAttnArchitecture
    if getattr(cls, '_dex_la_installed', False):
        if cls._dex_la_hidden_dim != hidden_dim or cls._dex_la_layout != layout:
            raise ValueError("Different LA layouts or widths require separate launcher processes")
        return
    previous=cls.load_checkpoint
    def load(self,path,strict=True):
        from safetensors import safe_open
        with safe_open(path,framework='pt') as handle:
            contains_la=any(k.startswith('la_backbone.') for k in handle.keys())
            if contains_la:
                check_linear_heads(handle, hidden_dim, layout)
        if contains_la:
            self.__class__=FAAS82WithLA
            self.attach_la(weight, hidden_dim, layout)
        result=previous(self,path,strict)
        if not contains_la:
            self.__class__=FAAS82WithLA
            self.attach_la(weight, hidden_dim, layout)
        return result
    cls.load_checkpoint=load
    cls._dex_la_hidden_dim = hidden_dim
    cls._dex_la_layout = layout
    cls._dex_la_installed=True
