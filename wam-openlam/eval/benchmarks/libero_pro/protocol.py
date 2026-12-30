"""VPP2 public800 for two native OpenWAM policies."""
import json,os,sys
from pro_sampling import POLICY_SEED,VIDEO_SEED
from pathlib import Path
ROOT=Path(__file__).resolve().parent
VPP2=Path(os.environ['VPP2_ROOT']).resolve()
REPO=Path(os.environ['LIBERO_PRO_ROOT']).resolve()
CORE=REPO/'liberopro/liberopro'
sys.path.insert(0,str(VPP2/'src'))
from vpp2.libero.protocols import PROTOCOLS,cells,REVISIONS
VPP_REV='a103a1e1784d3e45014549a82238894d3ed85959'
REV=REVISIONS['pro']
P=PROTOCOLS['pro']
assert P==dict(name='public800',trials=10,seed=42,settle=15,reset='task_init_state',seed_mode='benchmark_seed_sequence',init_start=1,episodes=800)
assert REV=='c86fc3b8293185a6f373677018ff3e37f8391602'
HORIZONS={s+'_'+a:n for s,n in [('libero_spatial',220),('libero_object',280),('libero_goal',300),('libero_10',520)] for a in ['swap','task']}
CASES=[(s,t) for sid,s,t in cells('pro') if sid is None]
assert CASES==[(s,t) for s in HORIZONS for t in range(10)]
INDEX=list(range(1,11))
def key(s,t):return f'{s}/{t}'
def expected(s,t):
    return dict(benchmark='pro',protocol='public800',task_suite=s,task_id=t,trial_seed_id=None,
        total_episodes=10,trial_seeds=INDEX,init_state_indices=INDEX,reset_mode=P['reset'],trial_seed_mode=P['seed_mode'],
        fresh_environment_per_episode=True,policy_seed=POLICY_SEED,video_seed=VIDEO_SEED,settle_steps=15,max_steps_per_episode=HORIZONS[s],
        action_horizon=32,replan_steps=10,denoise_steps=10,shift=5,binarize_gripper=True,libero_revision=REV,vpp2_revision=VPP_REV)
