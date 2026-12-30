"""Run one frozen official episode through the unchanged VLABench evaluator.
Each episode has its own process/result; completed cases are never overwritten.
"""
from pathlib import Path
import argparse,json,os,random,sys,time,traceback
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--track',required=True);p.add_argument('--task',required=True);p.add_argument('--episode',type=int,required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--implicit-replay',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2]
source=Path(os.environ['VLABENCH_REPO']).resolve()
bench=Path(__file__).resolve().parent
sys.path[:0]=[str(source),str(bench),str(root/'runtime')]
os.environ.update(VLABENCH_ROOT=str(source/'VLABench'),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
track=source/'VLABench/configs/evaluation/tracks'/f'{a.track}.json';episode_config=json.loads(track.read_text())[a.task][a.episode]
identity={'track':a.track,'task':a.task,'episode':a.episode,'seed':42+a.episode}
if a.implicit_replay:identity['physics']='guarded_implicit'
if a.output.exists():
 old=json.loads(a.output.read_text())
 if old.get('status')=='complete' and old['identity']==identity:print('REUSED_COMPLETED_CASE',a.output);raise SystemExit(0)
 raise SystemExit('Existing case has a different identity or an error; use an explicit new attempt file')
a.output.parent.mkdir(parents=True,exist_ok=True)
# Lock is a single-host process lock; formal workers have disjoint case plans.
import fcntl
lock=open(str(a.output)+'.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if a.output.exists():raise SystemExit('Another worker already wrote this case')
started=time.time();policy=None
try:
 import VLABench.robots
 import VLABench.tasks
 from VLABench.envs.dm_env import LM4ManipDMEnv
 # Execute the exact pinned native evaluator source without importing the
 # package __init__, which eagerly registers unrelated OpenVLA/PEFT policies.
 import importlib.util
 native_file=source/'VLABench/evaluation/evaluator/base.py'
 spec=importlib.util.spec_from_file_location('_openwam_vlabench_native_evaluator',native_file)
 native_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(native_module)
 Evaluator=native_module.Evaluator
 from single_eval import patch_intention_score_keyerror
 from openwam2vlabench_interface import OpenWAMVLABenchPolicy
 patch_intention_score_keyerror(LM4ManipDMEnv)
 from VLABench.configs import name2config
 from VLABench.utils.utils import find_key_by_value
 # Explicit per-episode RNG is part of THIS paired protocol, applied equally
 # to official-baseline and LA runs; frozen track configurations are unmodified.
 np.random.seed(identity['seed']);random.seed(identity['seed'])
 import torch
 torch.manual_seed(identity['seed'])
 class CheckedPolicy(OpenWAMVLABenchPolicy):
  def predict(self,obs,**kwargs):
   if not hasattr(self,'first_observation_receipt'):
    rgb=np.asarray(obs['rgb'])
    if rgb.ndim!=4 or rgb.shape[0]<4 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:raise ValueError(f'Unexpected RGB observations {rgb.shape}/{rgb.dtype}')
    self.first_observation_receipt={'rgb_shape':list(rgb.shape),'dtype':str(rgb.dtype),'selected_indices':[2,3,0],'views':[{'index':i,'std':float(rgb[i].std())} for i in [2,3,0]]}
    # Uniform observations can be native occlusion/unseen-texture outcomes.
    # The official policy consumes them; record diagnostics without changing RGB.
    self.first_observation_receipt['zero_variance_selected_views']=[x['index'] for x in self.first_observation_receipt['views'] if x['std']==0]
   return super().predict(obs,**kwargs)
 policy=CheckedPolicy(host='127.0.0.1',port=a.port,request_timeout=300,head_camera_index=2,left_wrist_camera_index=3,right_wrist_camera_index=0,send_state=True,state_dim=10,action_dim=10,gripper_open_threshold=.5,gripper_open_width=.04,robot_base_fallback=(0.,-.4,.78))
 pong=policy._client.ping()
 if pong.get('vlabench_evaluation',{}).get('benchmark')!='vlabench':
  raise ValueError('Expected a VLABench policy server on this port')
 evaluator=Evaluator(tasks=[a.task],n_episodes=1,episode_config={a.task:[episode_config]},max_substeps=1,save_dir=None,visulization=False,metrics=['success_rate','intention_score','progress_score'])
 limit=evaluator.task_configs.get(find_key_by_value(name2config,a.task),{}).get('evaluation',{}).get('max_episode_length',200)
 from contextlib import nullcontext
 manager=nullcontext()
 if a.implicit_replay:
  from stabilize import Guard
  manager=Guard(a.output.parent).install(LM4ManipDMEnv)
 policy.reset()
 with manager:
  info=evaluator.evaluate_single_episode(policy,a.task,a.episode,episode_config,seed=identity['seed'],max_episode_length=limit,unnorm_key='primitive')
 report={'status':'complete','identity':identity,'result':info,'observation':getattr(policy,'first_observation_receipt',None),'native_max_episode_length':limit,'started':started,'finished':time.time()}
except Exception as exc:
 report={'status':'error','identity':identity,'exception':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc(),'started':started,'finished':time.time()};print(report['traceback'],flush=True)
 # Official evaluate() catches and skips native episode exceptions. Only
 # recognized simulator faults are excluded here; unknown failures still stop.
 from native_exception_policy import exclusion_reason
 reason=exclusion_reason(exc)
 if reason is not None:
  report.update(status='complete',official_excluded=True,scoring_status=reason,result=None,observation=getattr(policy,'first_observation_receipt',None),exception_policy='native Evaluator.evaluate: excluded from task_infos; original exception retained')
finally:
 if policy is not None:policy.close()
# Atomic creation, no replace of existing results even on concurrent runs.
tmp=a.output.with_name(a.output.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(report,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
os.link(tmp,a.output);tmp.unlink();print(json.dumps({'status':report['status'],'output':str(a.output),'result':report.get('result')}),flush=True)
if report['status']!='complete':raise SystemExit(1)
