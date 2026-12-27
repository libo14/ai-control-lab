import os,sys,subprocess as sp,time,zipfile,json,hashlib,fcntl,traceback
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
lock=open('resume26.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def launch(script,tag):
 env=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='4',HF_HUB_DISABLE_PROGRESS_BARS='1')
 if script in ('cross28','inject28'):env.update(PYTHONPATH='/tmp/hf28',HF_DEACTIVATE_ASYNC_LOAD='1')
 print(time.ctime(),script,tag,flush=True)
 with open(script+'_'+tag+'26.log','a') as f:
  sp.run([sys.executable,'-u',script+'.py',tag],env=env,stdout=f,stderr=sp.STDOUT,check=True)
def extra(tag):
 for script,report in [('cross28','extra_'+tag+'/out.json'),('inject28','restore_'+tag+'/restore.json')]:
  if not P(report).exists():
   try:launch(script,tag);assert P(report).exists()
   except Exception:traceback.print_exc()
def main():
 for i in range(120):
  if P('renewQhash.json').exists():break
  time.sleep(10)
 q=json.load(open('renewQhash.json'));assert len(q)==33 and q==json.load(open('qhash.json'))
 launch('queue28','q4')
 assert P('q4/summary.json').exists() and P('../AMD28-q4.zip').exists()
 launch('compact28','q4')
 extra('q4')
first=not P('renewQhash.json').exists()
if first:extra('ink')
try:main()
except Exception:traceback.print_exc()
if not first:extra('ink')
out=P('../Replay28.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for tag in ['ink','q2','q4']:
  for f in P('restore_'+tag).glob('*'):z.write(f)
  for f in P('extra_'+tag).glob('*'):
   if not f.name.startswith('cross'):z.write(f)
  for f in P(tag).glob('*'):
   if f.suffix in ['.json','.jsonl'] or f.name=='risks.npz':z.write(f)
 for f in P('.').glob('*.py'):z.write(f)
 for f in ['new28.json','old28.json','ar28.json','historic_sae.json']:z.write(f)
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print('done',hashlib.sha256(out.read_bytes()).hexdigest())
for t in ('ink','q4','q2'):
 assert all(P(f).is_file() for f in [t+'/summary.json','extra_'+t+'/out.json','restore_'+t+'/restore.json']),t
print('complete')
