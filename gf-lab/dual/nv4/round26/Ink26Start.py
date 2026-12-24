import subprocess as sp,sys,os,time,shutil,traceback,fcntl
from pathlib import Path
root=Path('/mnt/workspace')
work=root/'Ink26'
work.mkdir(exist_ok=True)
os.chdir(work)
lock=open('process.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
log=open(root/'Ink26.log','a',buffering=1)
def report(*items):
 print(time.ctime(),*items,file=log,flush=True)
 print(*items,flush=True)
env=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='2',HF_DEACTIVATE_ASYNC_LOAD='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
def run(*args,ink=False):
 report('Run',args[0],args[1:3])
 sp.run(args,check=True,stdout=log,stderr=log,env=dict(env,PYTHONPATH='/tmp/ink26') if ink else env)
try:
 run('nvidia-smi','--query-gpu=name,memory.free','--format=csv')
 report('free GiB',[(s,shutil.disk_usage(s).free//2**30) for s in ['/tmp',str(root)]])
 f=Path('/tmp/ink26/transformers/models/inkling2_loop/modeling_inkling2_loop.py')
 if not f.exists():
  run(sys.executable,'-m','pip','install','--no-deps','--target','/tmp/ink26','transformers==5.27.1','huggingface_hub==2.8.0','tokenizers==0.23.3','safetensors==0.8.0')
 src=f.read_text()
 for key in ['gate_up_proj','down_proj']:
  term='self.'+key+'[expert_idx]'
  if term+'.to(current_state.device)' not in src: src=src.replace(term,term+'.to(current_state.device)')
 f.write_text(src)
 if not Path('/tmp/ink2/model-00001-of-00001.safetensors').exists():
  run('modelscope','download','--model','thinkingmachines/Inkling-2-Mini','--local_dir','/tmp/ink2')
 for name in ['Ink26Run.py','Ink26Train.py']:
  file=root/name
  report('Waiting for',name)
  for _ in range(720):
   if file.is_file() and file.read_text().strip().endswith('# READY'):break
   time.sleep(4)
  else:raise TimeoutError(name)
  shutil.copyfile(file,work/name)
  run(sys.executable,'-u',name,ink='Run' in name)
  report('Finished',name)
 report('ALL DONE')
except Exception:
 traceback.print_exc(file=log)
 raise
