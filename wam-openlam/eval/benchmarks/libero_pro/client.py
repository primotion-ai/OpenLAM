"""Native OpenWAM adapter, with the same simulator protocol as VPP2 PRO."""
import argparse
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from benchmarks.utils import WSPolicyClient
from libero_control_io import read,write

MODELS = ('baseline', 'p2')


class ProClient(WSPolicyClient):
    """Bind a job to the model advertised by the live policy server."""
    identity = None

    def ping(self):
        pong = super().ping()
        if pong.get('type') != 'pong' or pong.get('representation') != 'eef':
            raise ValueError('Expected a LIBERO-Pro EEF policy server')
        identity = pong.get('libero_pro')
        if not isinstance(identity, dict):
            raise ValueError('Server did not advertise a LIBERO-Pro checkpoint')
        model, digest = identity.get('model'), identity.get('weights_sha256')
        if (model not in MODELS or not isinstance(digest, str)
                or not re.fullmatch('[0-9a-f]{64}', digest)):
            raise ValueError('Missing or invalid LIBERO-Pro model or weights_sha256 in server handshake')
        current = dict(model=model, weights_sha256=digest)
        if self.identity is not None and self.identity != current:
            raise ValueError('LIBERO-Pro checkpoint changed during this job')
        self.identity = current
        return pong

    def _connect(self):
        if self._ws is not None:
            return
        super()._connect()
        # The policy pings on startup. Check any replacement socket before a retry.
        if self.identity is not None:
            self.ping()


def rollout(policy,task,initial,idx,limit):
    from protocol import P
    from vpp2.libero.libero_utils import get_libero_env,get_libero_dummy_action,get_libero_image
    from vpp2.libero.eval_helpers import reset_libero_episode
    env,_=get_libero_env(task,256,P['seed'])
    frames=[]
    try:
        obs=reset_libero_episode(env,initial,P['reset'],episode_seed=idx)
        for _ in range(P['settle']):
            obs,_,_,_=env.step(get_libero_dummy_action())
        policy.reset()
        for _ in range(limit):
            frames.append(get_libero_image(obs))
            action=policy.act(obs,str(task.language))
            assert action.shape==(7,) and np.isfinite(action).all()
            action[-1]=np.sign(action[-1])
            obs,_,done,_=env.step(action.tolist())
            if done:break
        return bool(done),frames
    finally:
        env.close()

def run(a):
    from sim import configure, task_data
    from protocol import CASES, HORIZONS, INDEX, ROOT, expected, key
    s,t=a.suite,a.task
    assert (s,t) in CASES
    configure([(s,t)])  # The unmodified VPP2 worker checks both cameras and state 1.
    from vpp2.libero.libero_utils import save_rollout_video
    from openwam2libero_interface import OpenWAMLiberoPolicy
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    task,states,meta=task_data(s,t)
    spec=read(ROOT/'state/plan.json')
    assert meta==spec['tasks'][key(s,t)]
    assert Path(sys.modules['openwam2libero_interface'].__file__).resolve().parent == ROOT.parent/'libero_plus'
    videos=a.output/'videos'
    videos.mkdir(parents=True)
    with ProClient(f'ws://127.0.0.1:{a.port}') as client:
        policy=OpenWAMLiberoPolicy(host='127.0.0.1',port=a.port,action_mode='eef',
                                   image_transform='rotate_180',_client=client)
        if a.model is not None and a.model != client.identity['model']:
            raise ValueError(f"Expected {a.model}, server loaded {client.identity['model']}")
        result=dict(expected(s,t),**meta,**client.identity,run_id=spec['run_id'],
            trials=[],success_episodes=[],failure_episodes=[],
            started=time.time(),camera_preflight=True)
        for i,state in enumerate(states):
            good,frames=rollout(policy,task,state,INDEX[i],HORIZONS[s])
            out=Path(save_rollout_video(videos,frames,f'task{t}_trial{i}',good,str(task.language)))
            assert out.stat().st_size>500
            row=dict(trial=i,seed=INDEX[i],init_state=INDEX[i],success=good,policy_steps=len(frames),video=str(out))
            del frames
            result['trials'].append(row)
            result['success_episodes' if good else 'failure_episodes'].append(i)
            write(a.output/'progress.json',dict(**client.identity,trials=result['trials'],at=time.time()))
            print(i,good,row['policy_steps'],flush=True)
    result.update(successes=len(result['success_episodes']),finished=time.time())
    write(a.output/'results.json',result)

if __name__=='__main__':
    from protocol import HORIZONS
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,help='Fail if the server loaded a different model')
    p.add_argument('--suite',choices=list(HORIZONS),required=True)
    p.add_argument('--task',type=int,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
