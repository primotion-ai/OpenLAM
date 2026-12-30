"""Official sided-v3 hand codec, with L/R wrist Rot6D in compact 82D.

Each side: xyz3 + rotation6 + FAAS32. Native side order remains right,left.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import native80

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT/'reference/faas_v3/contract.json'
EXPECTED_SHA256 = '57ec9c7b73d57e866b816924f3bea70b93a058ab379bd084bb8a1bb4526cc51c'
ROT = np.r_[3:9,44:50]


class FAAS82:
    def __init__(self, hand):
        if hashlib.sha256(CONTRACT.read_bytes()).hexdigest() != EXPECTED_SHA256:
            raise ValueError('FAAS contract hash mismatch')
        spec = importlib.util.spec_from_file_location('official_faas7',CONTRACT.parent/'faas7.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.contracts = json.loads(CONTRACT.read_text())['hands'][hand]['sides']
        self.codecs = {side:module.FAAS7(c) for side,c in self.contracts.items()}

    def encode(self, x, mask, kind):
        canonical, cm = native80.encode(x,mask,kind)
        out = np.zeros((*canonical.shape[:-1],82),np.float64)
        valid = np.zeros(out.shape,bool)
        for side,name,src,dst in ((0,'right',34,41),(1,'left',0,0)):
            codec = self.codecs[name]
            offset = 7 if kind == 'state' else 6
            n = codec.nj if kind == 'state' else codec.na
            m = mask[...,side,offset:offset+n]
            active = m.all(axis=-1)
            if np.any(m.any(axis=-1) != active) or mask[...,side,offset+n:].any():
                raise ValueError('Unexpected native hand validity contract')
            finger = np.where(active[...,None],x[...,side,offset:offset+n],0)
            out[...,dst:dst+9] = canonical[...,src:src+9]
            valid[...,dst:dst+9] = cm[...,src:src+9]
            out[...,dst+9:dst+41] = codec.state(finger) if kind == 'state' else codec.action(finger)
            valid[...,dst+9:dst+41] = active[...,None] & codec.mask
        return np.where(valid,out,0),valid

    def decode_action(self, y, native_mask):
        if y.shape[-1] != 82:
            raise ValueError('Expected FAAS82')
        canonical = np.zeros((*y.shape[:-1],80),np.float64)
        for name,src,dst in (('right',41,34),('left',0,0)):
            codec = self.codecs[name]
            canonical[...,dst:dst+9] = y[...,src:src+9]
            canonical[...,dst+10:dst+10+codec.na] = codec.decode(y[...,src+9:src+41])
        return native80.decode_action(canonical,native_mask)
