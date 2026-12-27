from pathlib import Path as P
import fcntl,sys,os,json,hashlib,subprocess as sp,time,traceback
os.chdir(P(__file__).resolve().parent)
lock=open('pipeline.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def stage(tag,script,*args):
 env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='5',HF_HUB_DISABLE_PROGRESS_BARS='1')
 if script=='collect2':env.update(PYTHONPATH='/tmp/hf28',HF_DEACTIVATE_ASYNC_LOAD='1')
 print(time.ctime(),tag,script,args,flush=True)
 with open(tag+'_'+script+''.join(args)+'.log','a') as f:
  sp.run([sys.executable,'-u',script+'.py',tag,*args],stdout=f,stderr=sp.STDOUT,env=env,check=True)
for tag in sys.argv[1:]:
 try:
  assert tag in ['ink','q4']
  if tag=='q4':
   q=json.load(open('qhash.json'));assert len(q)==33 and q==json.load(open('../gf-amd-1216/stage17/qhash.json'))
   assert all((P('/tmp/gf-q4')/n).is_file() for n in q)
  root=P(tag)
  if not (root/'summary.json').exists():
   stage(tag,'collect2')
   if not (root/'sae.json').exists():stage(tag,'sae2')
   for mode in ['last','multi']:
    if not (root/('av'+mode+'_report.json')).exists():stage(tag,'av2',mode)
   stage(tag,'evaluate28')
  stage(tag,'pack28')
  print(tag,'DONE',flush=True)
 except Exception:traceback.print_exc()
