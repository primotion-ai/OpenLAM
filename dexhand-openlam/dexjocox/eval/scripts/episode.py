import argparse,json,time
from pathlib import Path
import numpy as np
from websockets.sync.client import connect
from runtime import Runtime,PROTOCOL
from execution_contract import rollout
import msgpack_numpy as mp
p=argparse.ArgumentParser()
for k in ('server','hand','task','output'): p.add_argument('--'+k,required=True)
p.add_argument('--seed',type=int,required=True)
a=p.parse_args(); idx=a.seed; out=Path(a.output)
protocol=json.loads((Path(__file__).resolve().parents[1]/'configs/protocol.json').read_text())
assert protocol['base_seed']==10000000 and protocol['policy_seed_base']==2026122101
request=next(r for r in protocol['requests'] if r['task']==a.task and r['hand']==a.hand and r['seed']==idx)
scene=request['scene_seed']; seed=request['policy_seed']
# Each of the 20 policy seeds uses the same auxiliary draws on every hand and task.
seed_file = Path(__file__).resolve().parents[1]/'configs/auxiliary_seeds.json'
auxiliary = json.loads(seed_file.read_text())[str(seed)]
assert scene==PROTOCOL['test_scene_seeds'][a.task][idx] and seed==2026122101+idx
with connect(a.server,compression=None,max_size=None,open_timeout=60) as ws:
 meta=mp.unpackb(ws.recv(timeout=60))
 for k,v in dict(schema='benchmark7_eval80_h32_async_v2',action_horizon=32,layout='grouped80_v1',representation='native',action_units='physical_unnormalized',explicit_flow_noise=True).items(): assert meta[k]==v
 r=Runtime(a.task,a.hand,scene,'grouped80_v1','native')
 try:
  limit=int(r.e.contract['max_episode_steps']); count=0
  with (out/'physical_actions.npy-stream').open('xb') as trace:
   def infer(obs):
    global count
    ws.send(mp.packb(dict(obs, auxiliary_seed=auxiliary[count])));raw=ws.recv(timeout=600)
    if isinstance(raw,str):raise RuntimeError(raw)
    act=np.asarray(mp.unpackb(raw)['actions'])
    np.save(trace,act,allow_pickle=False)
    count+=1
    tmp=out/'progress.tmp';tmp.write_text(json.dumps(dict(planning_calls=count,steps=(count-1)*8)));tmp.replace(out/'progress.json')
    return act
   result=rollout(r,infer,np.random.default_rng(seed),limit,None,32,8)
   result={k:result[k] for k in ('success','terminated','truncated','steps','clipped_coordinates',
                                'hold_steps','inference_requests','inference_latencies','execution_mode') if k in result}
  assert np.isfinite(r.e._data.qpos).all() and np.isfinite(r.e._data.qvel).all()
  row=dict(task=a.task,hand=a.hand,index=idx,scene_seed=scene,policy_seed=seed,action_horizon=32,execution_horizon=8,server_metadata=meta,scope='original scenes, policy 2026122101-2026122120, 20 per cell',horizon=limit,**result)
  (out/'episode.json').write_text(json.dumps(row))
 finally:r.close()
