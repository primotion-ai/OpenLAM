"""Official LIBERO windows joined to labels by an externally verified episode map."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from dual_la import DualViewLabels, VIEWS
from libero_sft import reader_config


class NativeDataset:
    def __len__(self):
        return len(self.reader)

    def __getitem__(self, i):
        from openwam.model.architectures.utils.common import downsample_video_mask_to_latent
        r = self.reader
        j = int(np.searchsorted(r._cum_n_starts, i, side="right") - 1)
        start = int(r._ep_valid_start[j] + (i-r._cum_n_starts[j])*r._window_stride)
        row = r._eps_df.iloc[j]
        record = self.mapping[str(int(row.episode_index))]
        # Strict read: an internal retry on a different i would mislabel this window.
        sample = r._getitem_impl(i)
        target, valid = self.labels.window(record["variant"], record["episode_id"], int(row.length), start)
        visual = {"input_latents": self.video_cache.window(record, start)}
        return dict(**visual,
                    prompt=sample["prompt"], actions=sample["action"], action_is_pad=~sample["action_mask"],
                    proprio=sample["proprio"].reshape(80), proprio_mask=sample["proprio_mask"],
                    video_is_pad=downsample_video_mask_to_latent(~sample["video_mask"], temporal_factor=4, skip_first=True),
                    la_targets=torch.from_numpy(target), la_valid=torch.from_numpy(valid))
