import subprocess as sp,sys,os,time
from pathlib import Path as P
def run(*args):
 print('PHASE',args,time.ctime())
 sp.run([sys.executable,'-u',*args],check=True,env=dict(os.environ,PYTHONPATH='') if args[0]=='nla30.py' else os.environ)
if not P('probes.npz').exists():run('probes30.py')
for step,mode in enumerate(['patch','feedback']):
 if step==1 and not P('nla/done.json').exists():run('nla30.py')
 if not all(P(f'scan/{mode}{i:03}.npz').exists() for i in range(0,256,8)):run('collect.py',mode)
run('sae30.py')
run('audit.py')
run('pack.py')
print('ROUND30 COMPLETE',time.ctime())
