# Infrastructure-only: isolate native compilation from shared CPFS and other processes.
import os as _os, tempfile as _tempfile
from pathlib import Path as _Path
_local = _Path(_tempfile.mkdtemp(prefix="dexjoco-compile-", dir="/tmp"))
for _key, _name in [("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_EXTENSIONS_DIR", "extensions"), ("TMPDIR", "tmp")]:
    (_local / _name).mkdir()
    _os.environ[_key] = str(_local / _name)
_tempfile.tempdir = str(_local / "tmp")
print("DEX_LOCAL_COMPILE_CACHE", _local, "PID", _os.getpid(), flush=True)
import argparse,json,threading,queue
from concurrent.futures import Future
from pathlib import Path
from serve80 import handler_for
from websockets.sync.server import serve
from policy_bridge import Policy
parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--ckpt', type=Path, required=True)
args = parser.parse_args()
w = args.output
requests=queue.Queue()
model=Policy(args.ckpt)
class Proxy:
 def infer(self,obs,noise):
  future=Future()
  requests.put((obs,noise,future))
  return future.result()
handler=handler_for(Proxy(),'grouped80_v1','native',32,dict(flow_steps=10))
with serve(handler,'127.0.0.1',0,compression=None,max_size=None) as server:
 tmp=w/'ready.tmp';tmp.write_text(json.dumps(dict(server='ws://127.0.0.1:'+str(server.socket.getsockname()[1]))));tmp.replace(w/'ready.json')
 threading.Thread(target=server.serve_forever,daemon=True).start()
 while True:
  obs,noise,future=requests.get()
  try:future.set_result(model.infer(obs,noise))
  except Exception as exc:future.set_exception(exc)
