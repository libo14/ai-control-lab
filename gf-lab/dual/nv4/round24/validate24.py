from pathlib import Path
import numpy as np,json,hashlib,sys,struct,zipfile
from score24 import load
def read(p):return json.loads(Path(p).read_text(encoding="utf8"))
for line in Path('manifest.sha256').read_text().splitlines():
 h,n=line.split();assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h,n
for name,count in [('diag',256),('bench',2900),('external',108)]:
 fs=sorted(Path('.').glob(name+'[0-9]*.npz'))
 assert [f.name for f in fs]==[f'{name}{i:03}.npz' for i in range(0,dict(diag=128,bench=725,external=102)[name],dict(diag=8,bench=4,external=2)[name])]
 n=0
 for f in fs:
  with np.load(f) as d:
   x,y,l=d['a'],d['y'],d['l'];n+=len(y)
   assert x.shape==(len(y),3,2304) and y.shape==(len(y),4) and np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(y.sum(1),1) and (l>0).all()
 assert n==count
 print(name,n,len(fs))
assert len(read('factor.json'))==8 and len(read('receipts.json'))==2900
assert sum(r['n'] for r in read('public_scores.json').values())==108
assert np.array_equal(load('diag')[1][:,1,-1],np.load('new.npy'))
assert np.array_equal(load('bench')[1][:,3,-1],np.load('marked.npy'))
def weights(name):
 with open(name+'.safetensors','rb') as fh:
  header=json.loads(fh.read(int.from_bytes(fh.read(8),'little')))
  b=fh.read()
  out={}
  for k,v in header.items():
   start,end=v['data_offsets']
   assert v['dtype']=='F32' and np.isfinite(np.frombuffer(b[start:end],dtype='<f')).all(),k
   out[k]=hashlib.sha256(b[start:end]).hexdigest()
  assert len(out)==14,len(out)
  return out
for seed in [241,242,243]:
 base=weights(str(seed)+'_sft')
 for mode in ['sft','freezeAV','freezeAR','joint','semantic']:
  name=str(seed)+'_'+mode
  assert len(read(name+'_texts.json'))==225
  assert [read(name+'_metrics.json')[k]['n'] for k in ('val','test','ood')]==[50,125,50]
  w=weights(name)
  changes={k for k in w if w[k]!=base[k]}
  if mode=='freezeAV':assert changes and all(k.startswith('AR.') for k in changes)
  if mode=='freezeAR':assert changes and not any(k.startswith('AR.') for k in changes)
  if mode in ['joint','semantic']:assert any(k.startswith('AR.') for k in changes) and 'down' in changes
  if Path(name+'.pt').exists():
   with zipfile.ZipFile(name+'.pt') as z:assert z.testzip() is None
  print(name,len(changes))
print('VALIDATED')
