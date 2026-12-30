"""Reader core shared by CPU audit and the registered OpenWAM dataset."""
import json
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from native80 import normalize


class Native80Reader:
    def __init__(self, root, split='train', window_stride=1):
        self.root = Path(root)
        self.receipt = json.loads((self.root/'receipt.json').read_text())
        self.bundle = Path(self.receipt['bundle'])
        self.rows = [r for r in json.loads((self.root/'episodes.json').read_text()) if r['split'] == split]
        if not self.rows:
            raise ValueError(f'Empty {split} split')
        self.stats = json.loads((self.root/'normalization.json').read_text())
        self.dim = len(next(iter(self.stats.values()))['action']['q01'])
        self.stride = int(window_stride)
        if self.stride < 1:
            raise ValueError('window_stride must be positive')
        self.ends = np.cumsum([(r['steps']+self.stride-1)//self.stride for r in self.rows])
        self.cache = OrderedDict()
        self.normalization_stats_path = str(self.root/'normalization_stats.npy')

    def __len__(self):
        return int(self.ends[-1])

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = int(np.searchsorted(self.ends, index, side='right'))
        start = (index-(int(self.ends[ep-1]) if ep else 0))*self.stride
        return self.rows[ep], start

    def arrays(self, row):
        key = row['tensor']
        if key not in self.cache:
            with np.load(self.root/key, allow_pickle=False) as z:
                self.cache[key] = {k:z[k] for k in ('state','state_mask','action','action_mask')}
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        return self.cache[key]

    def sample(self, index, compose, decode_video=True):
        row, start = self.locate(index)
        z = self.arrays(row)
        count = min(32, row['steps']-start)
        action = np.zeros((32,self.dim), np.float64)
        am = np.zeros((32,self.dim), bool)
        action[:count], am[:count] = z['action'][start:start+count], z['action_mask'][start:start+count]
        pm = z['state_mask'][start:start+1]
        proprio = normalize(z['state'][start:start+1],pm,self.stats[row['hand']]['state']).astype(np.float32)
        action = normalize(action,am,self.stats[row['hand']]['action']).astype(np.float32)
        offsets = np.arange(0,33,4)
        vm = start+offsets < row['steps']
        indices = np.minimum(start+offsets,row['steps']-1)
        if not decode_video:
            return dict(video=[None]*9, first_frame_image=[None], prompt=row['prompt'],
                        action=action, action_mask=am, proprio=proprio, proprio_mask=pm,
                        video_mask=vm, vace_video=None)
        by_camera = {}
        for camera in ('front','wrist_left','wrist_right'):
            if camera not in row['videos']:
                continue
            info = row['videos'][camera]
            path = self.bundle/info['path']
            cap = cv2.VideoCapture(str(path))
            frames = {}
            try:
                if not cap.isOpened():
                    raise ValueError(f'Cannot open {path}')
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(indices[0]))
                wanted = set(indices.tolist())
                for t in range(int(indices[0]),int(indices[-1])+1):
                    ok, rgb = cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode {path} frame {t}')
                    if t in wanted:
                        frames[t] = Image.fromarray(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
            finally:
                cap.release()
            by_camera[camera] = [frames[int(t)] for t in indices]
        if 'front' not in by_camera:
            raise ValueError('Front camera is required')
        video = [compose({k:v[i] for k,v in by_camera.items()},
                         ['front','wrist_left','wrist_right'],384,320) for i in range(9)]
        return dict(video=video, first_frame_image=[video[0]], prompt=row['prompt'],
                    action=action,action_mask=am,proprio=proprio,proprio_mask=pm,
                    video_mask=vm,vace_video=None)
