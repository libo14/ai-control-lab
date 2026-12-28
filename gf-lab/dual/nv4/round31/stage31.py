from pathlib import Path as P
import json
srcs={n:P(n).read_text('utf8') for n in ['design31.py','run31.py','layer31.py','heads31.py','components31.py','router31.py','lens31.py']}
srcs['setup30.py']=P('../round30/setup30.py').read_text('utf8').replace('A10Round30','A10Round31')
for f in ['bench.py','prepare.py']:srcs[f]=P('../round30',f).read_text('utf8')
for n,s in srcs.items():compile(s,n,'exec')
code="""from pathlib import Path as P
import sys,os,subprocess as sp,time,hashlib
w=P('/mnt/workspace/A10Round31')
w.mkdir(exist_ok=True)
os.chdir(w)
assert len(list(P('../A10Round30/scan').glob('b*.npz')))==32
"""+'files='+repr(srcs)+"""
for name,src in files.items():
 compile(src,name,'exec')
 f=P(name)
 if f.exists() and f.read_text()!=src:raise RuntimeError('version conflict '+name)
 f.write_text(src)
"""
P('stage.cell').write_text(code,encoding='utf8')
start="""env31=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='2',HF_DEACTIVATE_ASYNC_LOAD='1',HF_HUB_DISABLE_PROGRESS_BARS='1',PYTHONPATH='/tmp/ink30')
with open('run31.log','ab') as log:
 sp.run([sys.executable,'-u','setup30.py'],stdout=log,stderr=log,check=True)
 sp.run([sys.executable,'-u','run31.py'],stdout=log,stderr=log,env=env31,check=True)
"""
data=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=c.splitlines(True)) for c in [code,start]],metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=5)
for i,c in enumerate(data['cells']):c['id']='r31cell'+str(i)
P('Round31.ipynb').write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
