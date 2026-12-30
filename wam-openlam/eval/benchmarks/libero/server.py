"""Use the normal P2 server, changing only the sampling seed for this process."""
import sys,os
from pathlib import Path
POLICY_SEED = 20261230
RUN_ID = "release"
root = Path(__file__).resolve().parents[2] / 'runtime'
def write(path,record):
    import json
    path.write_text(json.dumps(record,indent=2))

sys.path[:0]=[str(root/'third_party'),str(root)]
from openwam.deploy.engine import JointInferenceEngine

def install(receipt):
    original=JointInferenceEngine._filter_architecture_generate_kwargs
    reported=False
    def with_seed(self,kwargs):
        nonlocal reported
        params=original(self,dict(kwargs,seed=POLICY_SEED))
        if kwargs.get('seed')!=42 or params.get('seed')!=POLICY_SEED or len(params['schedule'])!=11:
            raise RuntimeError('Wrong P2 sampling configuration')
        if not reported:
            write(receipt,dict(pid=os.getpid(),run_id=RUN_ID,policy_seed=params['seed'],
                 default_seed=kwargs.get('seed'),denoise_steps=len(params['schedule'])-1))
            reported=True
        return params
    JointInferenceEngine._filter_architecture_generate_kwargs=with_seed

if __name__=='__main__':
    import torch
    from openwam.deploy.server import main
    torch.cuda.set_per_process_memory_fraction(0.46,0)
    install(Path(os.environ.get('SEED_RECEIPT','seed_receipt.json')))
    print('P2 sampling seed',POLICY_SEED,flush=True)
    main()
