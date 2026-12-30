"""Apply only the per-scene sampling bounds repair, then use the pinned P2 CLI."""
import os, sys
from pathlib import Path

SOURCE=Path(os.environ["ROBOTWIN_PATH"])/"envs/_base_task.py"
HERE=Path(__file__).resolve().parent
TASKS=("put_bottles_dustbin","dump_bin_bigbin")

def main():
    from benchmarks.robotwin import eval_policy_wrapper as official
    task=sys.argv[sys.argv.index('--task')+1]
    mode=sys.argv[sys.argv.index('--mode')+1]
    if task not in TASKS or mode!='demo_randomized':
        return official.main()
    op="run_eval"
    shared=HERE/'scenes/random'/task
    from scene_v2_bounds import install
    from scene_v2_guard import install as guard
    bootstrap=official.bootstrap_robotwin_module
    def initialize(*args,**kwargs):
        mod=bootstrap(*args,**kwargs)
        from envs._base_task import Base_Task
        if Path(sys.modules['envs._base_task'].__file__).resolve()!=SOURCE.resolve():
            raise ValueError('Unexpected native class')
        install(Base_Task)
        guard(Base_Task,op,shared)
        print('[P2] scene_v2_20261212 bounds fixed; seed=0; operation='+op,flush=True)
        return mod
    official.bootstrap_robotwin_module=initialize
    return official.main()

if __name__=='__main__':
    raise SystemExit(main())
