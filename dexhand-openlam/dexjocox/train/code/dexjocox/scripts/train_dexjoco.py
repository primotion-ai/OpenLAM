"""Register the project reader then enter the unmodified official Hydra trainer."""
from pathlib import Path
import runpy
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT.parent
if os.environ.get('DEXJOCO_ACCEL','1') == '1':
    for line in (ROOT/'scripts/fast.env').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            key,value=line.split('=',1)
            os.environ[key]=value
sys.path.insert(0,str(CODE))
from openwam.dataloader.bases import BaseDataset
from openwam.dataloader.registry import register_dataset
from openwam.dataloader.transforms.multiview import assemble_multiview_layout
from dataset_native80 import Native80Reader
import torch
from faas_model import install
install()


@register_dataset('dexjocox_native80')
@register_dataset('dexjocox_faas82')
class DexJoCoXDataset(BaseDataset):
    def __init__(self, reader):
        self.reader = reader
        self.feature_cache = None
        if os.environ.get('DEXJOCO_FEATURE_CACHE'):
            from feature_cache import FeatureCache, install as install_cache
            install_cache()
            self.feature_cache = FeatureCache(os.environ['DEXJOCO_FEATURE_CACHE'], reader)
            print(f'[feature-cache] complete cache enabled: {self.feature_cache.path}',flush=True)
        self.normalization_stats_path = reader.normalization_stats_path

    @classmethod
    def from_config(cls, config, split='train'):
        if config.num_frames != 33 or config.video_stride != 4:
            raise ValueError('Expected alpha33/stride4 temporal contract')
        if config.height != 384 or config.width != 320:
            raise ValueError('Expected Wuji 384x320 multiview canvas')
        if config.normalize_mode != 'quantile':
            raise ValueError('This reader uses training-only quantile stats')
        return cls(Native80Reader(config.dataset_dir,split,config.window_stride))

    def __len__(self):
        return len(self.reader)

    @property
    def action_dim(self):
        return self.reader.dim

    @property
    def state_dim(self):
        return self.reader.dim

    def __getitem__(self,index):
        sample = self.reader.sample(index,assemble_multiview_layout,decode_video=self.feature_cache is None)
        if self.feature_cache is not None:
            sample['_feature_cache'] = self.feature_cache.get(index,sample['prompt'])
        for key in ('action','action_mask','proprio','proprio_mask','video_mask'):
            sample[key] = torch.from_numpy(sample[key].copy())
        return sample


if __name__ == '__main__':
    runpy.run_path(str(CODE/'scripts/train.py'),run_name='__main__')
