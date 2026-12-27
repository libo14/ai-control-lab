"""Reassemble the Qwen4 run and recover compact arrays from the verified full archive."""
import hashlib,json,zipfile,io,sys,os,tempfile,shutil,importlib
from pathlib import Path as P
import numpy as np
here=P(__file__).resolve().parent
os.chdir(here)
folder=P.home()/'Downloads'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
index=P('Backup28-q4-index.json')
if not index.exists():shutil.copyfile(folder/index.name,index)
meta=json.loads(index.read_text())
info=meta['verified']['q4']
path=P('AMD28-q4.zip')
if not path.exists():
 tmp=path.with_suffix('.partial')
 with tmp.open('wb') as out:
  for i in range(info['parts']):
   with (folder/f'Backup28-q4-{i}.part').open('rb') as f:shutil.copyfileobj(f,out)
 assert sha(tmp)==info['sha256']
 tmp.replace(path)
assert sha(path)==info['sha256']==meta[path.name][1]
with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(dir=here) as tmp:
 base=P(tmp)/'AMD28';base.mkdir()
 m=json.loads(z.read('sha256.json'))
 assert len(m)==info['members'] and sorted(z.namelist())==sorted([*m,'sha256.json'])
 for name,h in m.items():
  assert (base/name).resolve().is_relative_to(base)
  assert hashlib.sha256(z.read(name)).hexdigest()==h
  z.extract(name,base)
 assert json.loads((base/'new28.json').read_bytes())==json.loads(P('new28.json').read_bytes())
 print('verified full archive',len(m),info['new'],info['checkpoints'])
 import compact28
 compact28.base=base
 os.chdir(base)
 try:compact28.compact('q4')
 finally:os.chdir(here)
 for name in ['Evidence28-q4.zip','Vectors28-0.npz','Vectors28-1.npz']:
  obj=P(tmp)/name
  if not P(name).exists():shutil.copyfile(obj,name)
  if name.endswith('.npz'):
   np.testing.assert_array_equal(np.load(name)['bf'],np.load(obj)['bf'])
  else:
   with zipfile.ZipFile(obj) as a,zipfile.ZipFile(name) as b:
    assert set(a.namelist())==set(b.namelist())
    for key in a.namelist():
     if key.endswith('.npz'):
      x=np.load(io.BytesIO(a.read(key)));y=np.load(io.BytesIO(b.read(key)))
      for k in x.files:np.testing.assert_array_equal(x[k],y[k])
     elif key!='manifest.json':assert a.read(key)==b.read(key)
for name in ['Replay28.zip','AMD28-ink.zip','AMD28-q2.zip']:
 if not P(name).exists():shutil.copyfile(folder/name,name)
 assert sha(P(name))==meta[name][1]
 print('verified',name)
