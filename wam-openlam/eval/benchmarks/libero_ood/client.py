"""VPP2 Modified LIBERO-OOD environment and native OpenWAM P2 WebSocket policy."""
import argparse
import os
import random
import time
from ood_protocol import *
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from vpp2.libero.libero_utils import (LIBERO_ENV_RESOLUTION, get_libero_env, get_libero_dummy_action,
                                      get_libero_image, save_rollout_video)
from vpp2.libero.eval_helpers import (resolve_task_bddl_path,resolve_max_steps,build_trial_initial_states,
                                      reset_libero_episode)
from openwam2libero_interface import OpenWAMLiberoPolicy

def atomic(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    os.replace(tmp,path)

def episode(env,policy,language,initial,seed,horizon):
    obs=reset_libero_episode(env,initial,P['reset'],episode_seed=seed)
    for _ in range(P['settle']):
        obs,_,_,_=env.step(get_libero_dummy_action())
    policy.reset()
    frames=[]
    for i in range(horizon):
        frames.append(get_libero_image(obs))
        # SyncInferenceExecutor keeps only the first 10 actions of each 32-action chunk.
        action=policy.act(obs,language)
        action[-1]=np.sign(action[-1])
        obs,_,done,_=env.step(action.tolist())
        if done:break
    return bool(done),frames

def run(a):
    assert Path(benchmark.__file__).resolve().is_relative_to(REPO)
    assert Path(get_libero_path('assets')).resolve()==REPO/'libero/libero/assets'
    assert LIBERO_ENV_RESOLUTION==256
    result=metadata(a.seed_id,a.suite,a.task)
    random.seed(7);np.random.seed(7);torch.manual_seed(7)
    suite=benchmark.get_benchmark_dict()[a.suite]()
    task=suite.get_task(a.task)
    bddl=Path(resolve_task_bddl_path(task,get_libero_path('bddl_files'))).resolve()
    entry=json.loads((ROOT/'state/task_manifest.json').read_text())[a.suite][a.task]
    if bddl.relative_to(REPO).as_posix()!=entry['bddl'] or task.language!=entry['language']:
        raise RuntimeError('Unexpected BDDL or instruction')
    initial=build_trial_initial_states(suite,a.task,P['trials'],P['reset'])
    assert initial==[None]*50
    result.update(task_description=task.language,bddl_file=entry['bddl'],
                  fresh_environment_per_episode=False,success_episodes=[],failure_episodes=[],
                  trials=[],gpu_id=int(os.environ['MUJOCO_EGL_DEVICE_ID']))
    videos=a.output/'videos'
    videos.mkdir(exist_ok=True)
    env,language=get_libero_env(task,LIBERO_ENV_RESOLUTION,P['seed'])
    policy=None
    try:
        policy=OpenWAMLiberoPolicy(host='127.0.0.1',port=a.port,action_mode='eef',image_transform='rotate_180')
        for i,state in enumerate(initial):
            seed=result['trial_seeds'][i]
            good,frames=episode(env,policy,language,state,seed,resolve_max_steps(a.suite))
            name=save_rollout_video(videos,frames,f'task{a.task}_trial{i}',good,language)
            if Path(name).stat().st_size<500:raise IOError('Incomplete MP4')
            row=dict(trial=i,seed=seed,success=good,policy_steps=len(frames),video=name)
            del frames
            result['trials'].append(row)
            result['success_episodes' if good else 'failure_episodes'].append(i)
            atomic(a.output/'progress.json',dict(trials=result['trials'],at=time.time()))
            print(json.dumps(row),flush=True)
    finally:
        env.close()
        if policy is not None:policy.close()
    result['successes']=len(result['success_episodes'])
    atomic(a.output/'results.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--suite',required=True,choices=SUITES)
    for flag in ('task','port','seed-id'):p.add_argument('--'+flag,required=True,type=int)
    p.add_argument('--output',required=True,type=Path)
    run(p.parse_args())
