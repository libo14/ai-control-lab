import zipfile,json,hashlib
from pathlib import Path as P
files={n:P(n).read_text('utf8') for n in ('probe.py','run.py','prepare.py','bench.py','loops.py','language.py','safety.py','resume.py')}
for k,s in files.items():compile(s,k,'exec')
code="""from pathlib import Path as P
import os,sys,subprocess as sp
wd=P('/mnt/workspace/A10Round33');wd.mkdir(exist_ok=True);os.chdir(wd)
files="""+repr(files)+"""
for name,data in files.items():
 compile(data,name,'exec')
 f=P(name)
 if f.exists() and f.read_text().strip()!=data.strip():raise ValueError(name+' differs')
 f.write_text(data)
sp.run([sys.executable,'-u','resume.py'],check=True)
"""
compile(code,'resume','exec')
P('Round33.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')),cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))])))
with zipfile.ZipFile('Round33-work.zip','w',8) as z:
 for f in sorted(P('.').glob('*')):
  if f.suffix in ('.py','.ipynb','.html','.json','.npz','.md'):z.write(f)
 for f in sorted(P('results').glob('*')):
  if f.suffix in ('.json','.npz') and '_' not in f.stem or f.name=='train_text.json':z.write(f)
with zipfile.ZipFile('Round33-work.zip') as z:assert z.testzip() is None
