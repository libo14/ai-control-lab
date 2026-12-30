import sys,os,subprocess as sp,hashlib
from pathlib import Path as P
wd=P('/mnt/workspace/A10Round33');wd.mkdir(exist_ok=True);os.chdir(wd)
assert len(list(P('../AMD32/stable').glob('b[0-9]*.npz')))==84
def run(*args):
 sp.run(args,check=True)
if not P('03.json').exists() or not P('probe.npz').exists():run(sys.executable,'-u','probe.py')
if not P('/tmp/ink30/transformers/models/inkling2_loop/modeling_inkling2_loop.py').exists():
 run(sys.executable,'-m','pip','install','--no-deps','--target','/tmp/ink30','transformers==5.27.1','huggingface_hub==2.8.0','tokenizers==0.23.3','safetensors==0.8.0')
run(sys.executable,'prepare.py')
if not P('/tmp/ink2/model-00001-of-00001.safetensors').exists():
 run('modelscope','download','--model','thinkingmachines/Inkling-2-Mini','--local_dir','/tmp/ink2')
assert hashlib.sha256(P('/tmp/ink2/config.json').read_bytes()).hexdigest()=='a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2'
env=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='2',HF_DEACTIVATE_ASYNC_LOAD='1',HF_HUB_DISABLE_PROGRESS_BARS='1',PYTHONPATH='/tmp/ink30')
sp.run([sys.executable,'-u','run.py'],env=env,check=True)
