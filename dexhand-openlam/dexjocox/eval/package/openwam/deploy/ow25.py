"""RGB observation adapter for the OW25 native-space joint sampler."""
import torch
from lam_scaling.downstream.openwam.architectures.video_la_action import VideoLAAction


class OW25Policy(VideoLAAction):
    @torch.inference_mode()
    def generate(self, schedule, prompt, *, first_frame_image, proprio, seed=42,
                 num_frames=9, action_num_frames=33, height=384, width=320,
                 tiled=True, shift=5., decode_video=False, active_action_mask=None,
                 prompt_embed_cache=None, vace_cache=None, vace_video=None, **options):
        if (len(schedule)-1, num_frames, action_num_frames, height, width) != (20, 9, 33, 384, 320):
            raise ValueError("OW25 expects 20 denoising steps, 9 visual frames and 32 actions")
        if options.get("cfg_scale", 1.) != 1. or options.get("dit_cache") is not None:
            raise ValueError("OW25 requires one joint three-stream forward per step")
        inputs = self.video_backbone.preprocess_input_for_inference(
            prompt=prompt, vace_video=vace_video, first_frame_image=first_frame_image,
            num_frames=num_frames, height=height, width=width, seed=seed,
            num_inference_steps=20, shift=shift, tiled=tiled,
            vace_cache=vace_cache, prompt_embed_cache=prompt_embed_cache, cfg_scale=1., cfg_merge=False,
        )
        inputs["proprio"] = proprio.to(device=self.device, dtype=self.dtype)
        first = inputs.get("first_frame_latents")
        if first is not None:
            inputs["latents"] = inputs["latents"].clone()
            inputs["latents"][:, :, :first.shape[2]] = first
        out = self.sample_preprocessed(inputs, steps=20, seed=seed, active_action_mask=active_action_mask)
        actions = out["actions"][0].float().cpu().numpy()
        if self.normalizer is not None:
            actions = self.normalizer.unnormalize(actions)
        video = self.video_backbone.decode_video(out["video_latents"], tiled=tiled) if decode_video else None
        return {"actions": actions, "video": video}
