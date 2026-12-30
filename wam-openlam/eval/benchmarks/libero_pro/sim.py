from protocol import *
import re, numpy as np, torch
from types import SimpleNamespace as NS
from vpp2.libero.worker import check_runtime
cfg=NS(release_benchmark_root=str(REPO),release_benchmark='pro')
def configure(tasks):
    check_runtime(cfg,tasks)
    from libero.libero import get_libero_path
    for name,sub in [('assets','assets'),('bddl_files','bddl_files'),('init_states','init_files')]:
        assert Path(get_libero_path(name)).resolve()==(CORE/sub).resolve()
def task_data(s,t):
    from libero.libero import benchmark,get_libero_path
    from vpp2.libero.eval_helpers import build_trial_initial_states,resolve_max_steps,load_trusted_task_init_states
    suite=benchmark.get_benchmark_dict()[s]()
    task=suite.get_task(t)
    assert suite.n_tasks==10 and task.problem_folder==s
    bddl=CORE/'bddl_files'/s/task.bddl_file
    prompt=re.search(r'\(:language\s+([^)]*)\)',bddl.read_text(),re.S).group(1)
    assert ' '.join(prompt.split()).strip('"')==' '.join(str(task.language).split()).strip('"')
    if (s,t)==('libero_spatial_task',0):assert 'not between' in task.language.lower()
    states=load_trusted_task_init_states(suite,t)
    selected=build_trial_initial_states(suite,t,10,P['reset'],init_state_start=1)
    assert len(states)==50 and len(selected)==10 and resolve_max_steps(s)==HORIZONS[s]
    assert all(np.array_equal(a,states[i]) and np.isfinite(a).all() for i,a in enumerate(selected,1))
    meta=dict(task_description=str(task.language),bddl_file=task.bddl_file,init_file=task.init_states_file)
    return task,selected,meta
