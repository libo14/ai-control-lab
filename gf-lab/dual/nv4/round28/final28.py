import fcntl,time,sys,os,json,subprocess as sp,hashlib,zipfile
from pathlib import Path as P
lock=open('pipeline.lock','w')
while not any(k in P('follow28.log').read_text() for k in ['cross q2','done','Traceback']):time.sleep(5)
fcntl.flock(lock,fcntl.LOCK_EX)
for tag in ('q2','ink','q4'):
 if not (P(tag)/'summary.json').exists():continue
 env=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='4',HF_HUB_DISABLE_PROGRESS_BARS='1')
 if tag!='q2':env.update(PYTHONPATH='/tmp/hf28',HF_DEACTIVATE_ASYNC_LOAD='1')
 print(tag,time.ctime())
 with open('inject_'+tag+'.log','a') as log:
  r=sp.run([sys.executable,'-u','inject28.py',tag],env=env,stdout=log,stderr=sp.STDOUT)
  print(tag,r.returncode)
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
