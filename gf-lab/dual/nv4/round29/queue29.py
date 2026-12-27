from pathlib import Path as P
import time,sys,subprocess as sp,os,fcntl
lock=open('train.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for mode,rank,width in [('multi',8,128),('last',8,128),('multi',4,128),('multi',8,64)]:
 for tag in ['ink','q4']:
  n=f'{tag}_{mode}_{rank}_{width}'
  if (P('models')/n/'done.json').exists():continue
  print(time.ctime(),n,flush=True)
  with open(n+'.log','a') as f:
   sp.run([sys.executable,'-u','train29.py',tag,mode,str(rank),str(width)],stdout=f,stderr=sp.STDOUT,check=True)
print('TRAINED')
