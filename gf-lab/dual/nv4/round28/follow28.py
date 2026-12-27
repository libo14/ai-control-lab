import fcntl,sys,os,subprocess as sp,time,json
from pathlib import Path as P
lock=open('pipeline.lock','w')
print('waiting for main')
fcntl.flock(lock,fcntl.LOCK_EX)
for tag in ('q2','ink','q4'):
 if not (P(tag)/'summary.json').exists():
  print('missing',tag);continue
 print(time.ctime(),'cross',tag)
 env=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='4',HF_HUB_DISABLE_PROGRESS_BARS='1')
 if tag!='q2':env.update(PYTHONPATH='/tmp/hf28',HF_DEACTIVATE_ASYNC_LOAD='1')
 with open('cross_'+tag+'.log','a') as out:
  r=sp.run([sys.executable,'-u','cross28.py',tag],env=env,stdout=out,stderr=sp.STDOUT)
  print(tag,r.returncode)
import zipfile,hashlib
target=P('../Cross28-summary.zip')
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
 for tag in ('q2','ink','q4'):
  for p in (P('extra_'+tag)).glob('*'):
   if p.name in ['score.npz','records.json','out.json','parity.json','spec.json']:z.write(p)
  for p in P(tag).glob('*.json'):z.write(p)
  for f in ['risks.npz','replay.jsonl']:
   if (P(tag)/f).exists():z.write(P(tag)/f)
 for p in P('.').glob('*.py'):z.write(p)
 for p in ['new28.json','old28.json','ar28.json','historic_sae.json']:z.write(p)
print('done',hashlib.sha256(target.read_bytes()).hexdigest())
