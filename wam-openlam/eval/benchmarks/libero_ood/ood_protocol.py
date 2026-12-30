"""Immutable Modified LIBERO-OOD protocol shared by the CPU queue and simulator."""
from pathlib import Path
import csv
import sys
import json

import os
ROOT = Path(__file__).resolve().parent
REPO = Path(os.environ['LIBERO_OOD_ROOT']).resolve()
VPP2 = Path(os.environ['VPP2_ROOT']).resolve()
VPP_REV = 'a103a1e1784d3e45014549a82238894d3ed85959'
sys.path.insert(0, str(VPP2/'src'))
from vpp2.libero.protocols import PROTOCOLS, cells, REVISIONS

P = PROTOCOLS['ood']
REVISION = REVISIONS['ood']
CELLS = tuple(cells('ood'))
HORIZONS = dict(libero_spatial_ood=330, libero_object_ood=420, libero_goal_ood=450)
SUITES = tuple(HORIZONS)
assert P == dict(name='paper4500', trials=50, seed=7, settle=10, reset='random',
                 seed_mode='task_episode_hash', init_start=0, episodes=4500)
assert set(CELLS)=={(i,s,t) for i in range(3) for s in SUITES for t in range(10)} and len(CELLS)==90
assert REVISION=='587a6cbf64f16c7b87fa5805dc0ed934192239a4'
BACKEND='openwam_p2_eef10'

def trial_seeds(seed_id, suite, task):
    """Read the released trial order directly from the evaluation grid."""
    with (ROOT.parents[1] / 'tasks/libero_ood.csv').open(newline='') as stream:
        seeds = {int(row['trial']): int(row['env_seed']) for row in csv.DictReader(stream)
                 if row['suite'] == suite and int(row['task']) == task and int(row['seed_id']) == seed_id}
    return [seeds[i] for i in range(P['trials'])]


def metadata(seed_id, suite, task):
    assert (seed_id,suite,task) in CELLS
    return dict(benchmark='ood',protocol=P['name'],libero_revision=REVISION,vpp2_revision=VPP_REV,
        task_suite=suite,task_id=task,trial_seed_id=seed_id,
        total_episodes=50,reset_mode=P['reset'],trial_seed_mode=P['seed_mode'],
        policy_seed=7,video_seed=8,settle_steps=10,
        policy_backend=BACKEND,max_steps_per_episode=HORIZONS[suite],
        init_state_indices=list(range(50)),trial_seeds=trial_seeds(seed_id,suite,task),
        action_horizon=32,replan_steps=10,denoise_steps=10,shift=5.0,binarize_gripper=True)
