"""Decode FAAS actions into the native 80-D simulator protocol.

The client supplies the 80-D noise and an auxiliary seed per planning call.
The latter controls the two FAAS82 columns and the other diffusion streams.
"""
import os
from pathlib import Path
import numpy as np
from PIL import Image
import native80
from faas82 import FAAS82



def unpack_observation(obs):
    x=np.zeros((2,31),np.float64); sm=np.zeros_like(x,bool)
    am=np.zeros((2,28),bool)
    for side in range(2):
        x[side,:7]=obs['state'][side*7:side*7+7]
        sm[side,:7]=obs['state_mask'][side*7:side*7+7]
        x[side,7:]=obs['state'][14+side*32:14+side*32+24]
        sm[side,7:]=obs['state_mask'][14+side*32:14+side*32+24]
        am[side,:6]=obs['action_mask'][side*6:side*6+6]
        am[side,6:]=obs['action_mask'][12+side*32:12+side*32+22]
    return x,sm,am


def pack_actions(native):
    out=np.zeros((*native.shape[:-2],80),np.float64)
    for side in range(2):
        out[...,side*6:side*6+6]=native[...,side,:6]
        out[...,12+side*32:12+side*32+22]=native[...,side,6:]
    return out


class Policy:
    def __init__(self,checkpoint):
        import torch
        from eval_policy import checkpoint_factory
        factory = checkpoint_factory(checkpoint)
        from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
        directory=Path(checkpoint) if Path(checkpoint).is_dir() else Path(checkpoint).parent
        self.stats=np.load(directory/'normalization_stats.npy',allow_pickle=True).item()['groups']
        _,self.model,_=build_architecture_from_ckpt_dir(str(checkpoint),weights_required=True,architecture_factory=factory)
        self.model.set_dtype_device(torch.bfloat16,torch.device(os.environ.get('DEXJOCO_POLICY_DEVICE', 'cuda')))
        self.model.eval()
        self.dim=self.model.action_dim
        if self.dim not in (80,82): raise ValueError('Expected native80 or FAAS82')
        self.codecs={h:FAAS82(h) for h in self.stats} if self.dim==82 else {}

    def infer(self,obs,noise):
        import torch
        from openwam.dataloader.transforms.multiview import assemble_multiview_layout
        from openwam.deploy.denoise_schedule import schedule_sync
        noise=np.asarray(noise,dtype=np.float32)
        if noise.shape!=(32,80) or not np.isfinite(noise).all(): raise ValueError('Expected explicit 32x80 noise')
        if 'auxiliary_seed' in obs:
            seed = int(obs['auxiliary_seed'])
        else:
            # A native client may provide only the explicit 80-D action noise.
            state = np.random.SeedSequence(noise.astype('<f4').view('<u4').ravel())
            seed = int(state.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 1)
        if self.dim==82:
            noise=np.concatenate([noise,np.random.default_rng(seed).standard_normal((32,2)).astype(np.float32)],axis=-1)
        hand=obs['hand']; x,sm,am=unpack_observation(obs)
        codec=self.codecs.get(hand)
        encode=codec.encode if codec else native80.encode
        state,state_mask=encode(x,sm,'state')
        _,action_mask=encode(np.zeros_like(am,dtype=np.float64),am,'action')
        state=native80.normalize(state,state_mask,self.stats[hand]['state'])
        frames={}
        for i,(camera,key) in enumerate((('front','base'),('wrist_left','wrist_left'),('wrist_right','wrist_right'))):
            if obs['image_mask'][i]: frames[camera]=Image.fromarray(np.asarray(obs[key],np.uint8))
        canvas=assemble_multiview_layout(frames,['front','wrist_left','wrist_right'],384,320)
        schedule=schedule_sync(self.model.video_backbone.scheduler,self.model.action_backbone.scheduler,10,
                               self.model.action_backbone.shift_action or 5.,
                               shift_video=self.model.video_backbone.shift_video or 5.)
        extras = {'camera_mask': obs['image_mask']} if hasattr(self.model, 'la_backbone') else {}
        with torch.inference_mode():
            result=self.model.generate(schedule,f"Embodiment: {hand}. {obs['prompt']}",
                first_frame_image=[canvas],num_frames=9,action_num_frames=33,num_inference_steps=10,
                height=384,width=320,seed=seed,decode_video=False,
                proprio=torch.tensor(state[None,None],dtype=torch.float32),
                active_action_mask=torch.tensor(action_mask),initial_action_noise=torch.tensor(noise[None]), **extras)
        physical=native80.denormalize(result['actions'],action_mask,self.stats[hand]['action'])
        decoded=codec.decode_action(physical,am) if codec else native80.decode_action(physical,am)
        return {'actions':pack_actions(decoded)}


def create_policy(checkpoint):
    return Policy(checkpoint)
