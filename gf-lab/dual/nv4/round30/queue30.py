import os,sys,subprocess as sp,fcntl,time,hashlib,json,shutil
from pathlib import Path as P
lock=open('queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
print('started',time.ctime(),shutil.disk_usage('.').free//2**20)
assert hashlib.sha256(P('bench.json').read_bytes()).hexdigest()=='d906d75b4ca2071f78c2f69626a9ff6bb9e8ee53fca66a7a506f211abdeb2c55'
assert hashlib.sha256(P('/tmp/ink2/config.json').read_bytes()).hexdigest()=='a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2'
def job(*args):
 print('RUN',args,time.ctime(),flush=True)
 sp.run([sys.executable,'-u',*args],check=True)
 print('DONE',args,time.ctime(),flush=True)
if not all(P(f'scan/b{i:04}.npz').exists() for i in range(0,2048,64)):job('collect.py','scan')
for _ in range(900):
 if P('continue30.py').exists():break
 time.sleep(5)
if P('continue30.py').exists():job('continue30.py')
