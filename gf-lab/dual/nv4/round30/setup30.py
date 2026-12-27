import os,sys,subprocess as sp,shutil,time,fcntl
from pathlib import Path as P
w=P('/mnt/workspace/A10Round30')
os.chdir(w)
lock=open('setup.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def run(*args):
 print(time.ctime(),args[:3],flush=True)
 sp.run(args,check=True)
run('nvidia-smi','--query-gpu=name,memory.free','--format=csv')
print('freeGB',[(s,shutil.disk_usage(s).free//2**30) for s in ['/tmp',str(w)]],flush=True)
run(sys.executable,'bench.py')
assert __import__('hashlib').sha256(P('bench.json').read_bytes()).hexdigest()=='d906d75b4ca2071f78c2f69626a9ff6bb9e8ee53fca66a7a506f211abdeb2c55'
if not P('/tmp/ink30/transformers/models/inkling2_loop/modeling_inkling2_loop.py').exists():
 run(sys.executable,'-m','pip','install','--no-deps','--target','/tmp/ink30','transformers==5.27.1','huggingface_hub==2.8.0','tokenizers==0.23.3','safetensors==0.8.0')
run(sys.executable,'prepare.py')
if not P('/tmp/ink2/model-00001-of-00001.safetensors').exists():
 run('modelscope','download','--model','thinkingmachines/Inkling-2-Mini','--local_dir','/tmp/ink2')
print('setup ok',time.ctime())
