"""Precache-only episode decoder: reuse exact composed frames across windows."""
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from openwam.dataloader.transforms.multiview import assemble_multiview_layout


class EpisodeDecodeDataset(Dataset):
    def __init__(self,dataset):
        self.dataset=dataset
        self.key=None
        self.frames=None
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self,index):
        reader=self.dataset.reader
        row,start=reader.locate(index)
        key=row['tensor']
        if self.key!=key:
            caps={k:cv2.VideoCapture(str(reader.bundle/v['path'])) for k,v in row['videos'].items()}
            frames=[]
            try:
                for t in range(row['steps']):
                    cameras={}
                    for name,cap in caps.items():
                        ok,bgr=cap.read()
                        if not ok:
                            raise ValueError(f'Failed sequential decode: {key}, {name}, {t}')
                        cameras[name]=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                    frames.append(assemble_multiview_layout(cameras,['front','wrist_left','wrist_right'],384,320))
            finally:
                for cap in caps.values():
                    cap.release()
            # Bitwise check seek vs sequential decode for each episode handled by each worker.
            reference=reader.sample(index,assemble_multiview_layout)
            indices=np.minimum(start+np.arange(0,33,4),row['steps']-1)
            for expected,t in zip(reference['video'],indices):
                if not np.array_equal(np.asarray(expected),np.asarray(frames[int(t)])):
                    raise ValueError(f'Sequential/seek pixels differ: {key}, {t}')
            self.key,self.frames=key,frames
        sample=reader.sample(index,None,decode_video=False)
        indices=np.minimum(start+np.arange(0,33,4),row['steps']-1)
        sample['video']=[self.frames[int(t)] for t in indices]
        sample['first_frame_image']=[sample['video'][0]]
        return sample
