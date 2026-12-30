"""VPP2 original2000 environment protocol with the native OpenWAM policy."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

REPO=Path(os.environ['LIBERO_ROOT']).resolve()
sys.path.insert(0,str(REPO))
from libero.libero import benchmark,get_libero_path
import libero.libero
assert Path(libero.libero.__file__).resolve().is_relative_to(REPO.resolve()), 'Wrong LIBERO package'
from openwam2libero_interface import OpenWAMLiberoPolicy

def load_states(suite,task):
    old=torch.load
    def trusted(*a,**kw):kw.setdefault('weights_only',False);return old(*a,**kw)
    torch.load=trusted
    try:return suite.get_task_init_states(task)
    finally:torch.load=old

def run_trials(env,policy,states,instruction,max_steps,progress):
    trials=[]
    for index in range(50):
        env.reset();obs=env.set_init_state(states[index])
        for _ in range(30):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        policy.reset()
        success=False
        for i in range(max_steps):
            obs,_,done,_=env.step(policy.act(obs,instruction))
            if done:success=True;break
        trials.append(dict(trial=index,success=bool(success),policy_steps=i+1))
        temp=progress.with_suffix('.tmp');temp.write_text(json.dumps(dict(trials=trials,at=time.time())))
        os.replace(temp,progress)
        print(json.dumps(trials[-1]),flush=True)
    return trials

def main():
    p=argparse.ArgumentParser();p.add_argument('--inspect',action='store_true')
    p.add_argument('--suite',choices=('libero_spatial','libero_object','libero_goal','libero_10'));p.add_argument('--task',type=int,choices=range(10));p.add_argument('--port',type=int)
    p.add_argument('--output',type=Path);a=p.parse_args()
    if a.inspect:
        from importlib.metadata import version
        assert version('robosuite')=='1.4.0' and version('mujoco')=='3.3.2'
        rows=[]
        for name in ('libero_spatial','libero_object','libero_goal','libero_10'):
            suite=benchmark.get_benchmark_dict()[name]();assert suite.n_tasks==10
            for taskid in range(10):
                task=suite.get_task(taskid);states=load_states(suite,taskid);assert len(states)>=50
                bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
                assert bddl.is_file()
                rows.append(dict(suite=name,task=taskid,states=len(states),bddl_file=task.bddl_file))
        print(json.dumps(dict(tasks=rows,libero_file=libero.libero.__file__,robosuite=version('robosuite'),mujoco=version('mujoco'))));return
    from libero.libero.envs import OffScreenRenderEnv
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    suite=benchmark.get_benchmark_dict()[a.suite]();task=suite.get_task(a.task)
    states=load_states(suite,a.task);assert len(states)>=50
    bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
    env.seed(42)
    policy=None
    a.output.mkdir(parents=True,exist_ok=True)
    max_steps=700 if a.suite=='libero_10' else 400
    try:
        policy=OpenWAMLiberoPolicy(host='127.0.0.1',port=a.port,action_mode='eef',image_transform='rotate_180')
        trials=run_trials(env,policy,states,task.language,max_steps,a.output/'progress.json')
    finally:
        env.close()
        if policy is not None:policy.close()
    result=dict(protocol='vpp2_original2000_openwam',libero_revision='8f1084e3132a39270c3a13ebe37270a43ece2a01',
        suite=a.suite,task_id=a.task,seed=42,max_steps=max_steps,settle_steps=30,
        init_state_indices=list(range(50)),reset_mode='task_init_state',trial_seed_mode='sequential',
        instruction=task.language,action_mode='eef',trials=trials,successes=sum(t['success'] for t in trials))
    tmp=a.output/'results.tmp';tmp.write_text(json.dumps(result,indent=2));os.replace(tmp,a.output/'results.json')

if __name__=='__main__':main()
