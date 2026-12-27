from pathlib import Path as P
import numpy as np,json,zipfile,hashlib
def load(name):return json.loads(P(name).read_bytes())
def auc(x,y):
 diff=x[y,None]-x[~y]
 return ((diff>0)+.5*(diff==0)).mean()
z=np.load('probes.npz')
rows=load('bench.json')
pred=z['pred'][-256:];y=z['y'][-256:]
assert np.array_equal(y,[r['letter'] for r in rows[-256:]])
e=pred!=y;rv=np.array([r['reverse'] for r in rows[-256:]])
def check(s,m):
 assert abs(auc(s,e)-m['test'])<1e-10
 total=0
 for b in (0,1):
  ids=np.where(rv==b)[0]
  total+=sum(e[sorted(ids,key=lambda i:-s[i])[:25]])
 assert total==m['hits']
for key,name in [('gap','margin'),('frozen','frozen')]:check(z[key][-256:],load('primary.json')[name])
for i,q in enumerate(load('sites.json')['probes']):check(z[f'{i}_out'][-256:,0],q)
print('50 rankings verified')
a=load('audit.json')
with zipfile.ZipFile('A10-R30-effects.zip') as f:
 import io
 for mode in ('patch','feedback'):
  parts=[np.load(io.BytesIO(f.read(f'scan/{mode}{i:03}.npz'))) for i in range(0,256,8)]
  def cat(key):return np.concatenate([b[key] for b in parts])
  assert np.array_equal(cat('ix'),np.arange(1792,2048))
  base=cat('base');bp=base.argmax(1)
  for k,v in a[mode]['arms'].items():
   s=cat(k);q=s.argmax(1)
   if k.startswith('identity'):assert np.array_equal(s,base)
   assert sum(q==y)==v['correct'] and sum(q!=bp)==v['flips']
   assert sum((q==y)&(bp!=y))==v['gain'] and sum((q!=y)&(bp==y))==v['lost']
   if mode=='feedback':assert sum(q!=cat('generated').argmax(1))==a[mode]['vs_generated'][k]
  print(mode,'verified')
m=load('manifest.json')
for f in sorted(P('.').glob('A10-R30-*.zip')):
 with zipfile.ZipFile(f) as archive:
  for n in archive.namelist():
   if n=='manifest.json':continue
   b=archive.read(n)
   assert [len(b),hashlib.sha256(b).hexdigest()]==m[n]
   if n.endswith('.pt'):assert zipfile.ZipFile(io.BytesIO(b)).testzip() is None
   if n.endswith('.safetensors'):
    h=int.from_bytes(b[:8],'little');meta=json.loads(b[8:8+h]);assert max(k['data_offsets'][1] for key,k in meta.items() if key!='__metadata__')==len(b)-8-h
   if n.startswith('scan/b') and n.endswith('.npz'):
    batch=np.load(io.BytesIO(b));x=batch['x'];ids=batch['ix']
    assert x.shape==(64,48,2304) and np.array_equal(batch['a'].argmax(1),z['pred'][ids])
    old=np.load('frozen.npz')
    X=x[:,41]
    if X.dtype==np.uint16:X=(X.astype('uint32')<<16).view('float32')
    X=X-old['mu'];v=X/np.maximum(1e-10,np.linalg.norm(X,axis=1,keepdims=True))@old['w']+old['c']
    assert np.allclose(v,z['frozen'][ids],atol=1e-5)
 print(f.name,'verified')
