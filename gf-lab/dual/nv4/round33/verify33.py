from pathlib import Path as P
import zipfile,json,hashlib,numpy as np,sys
def verify(p):
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  names=z.namelist()
  assert len(names)==len(set(names))
  for i in range(1,25):
   path=('results/' if i>=4 else '')+f'{i:02}.json'
   d=json.loads(z.read(path));print(i,str(d)[:180])
  for n in names:
   if n.endswith('.npz'):
    import io
    with np.load(io.BytesIO(z.read(n))) as d:
     for k in d.files:assert np.isfinite(d[k]).all(),(n,k)
   if n.endswith('.pt'):
    with zipfile.ZipFile(io.BytesIO(z.read(n))) as w:assert w.testzip() is None
  if 'full' in p.name:
   for tag in ('AB','CD','XY','JK','word','path'):
    for j in range(0,128,32):
     with np.load(io.BytesIO(z.read(f'results/{tag}_{j}.npz'))) as d:
      assert d['x'].shape==(32,48,2304) and d['a'].shape==(32,2)
      assert np.array_equal(d['ix'],np.arange(j,j+32))
   assert all('results/'+s+'.pt' in names for s in ('av0','av1','ar'))
  rows=json.loads(z.read('results/replay.json'));assert len(rows)==768
  assert all(i==r['id'] and int(r['truth']!=r['choice'])==r['error'] for i,r in enumerate(rows))
  for n in names:
   if n.startswith('results/') and '..' not in n:z.extract(n)
 print(hashlib.sha256(p.read_bytes()).hexdigest(),len(names))
if __name__=='__main__':verify(P(sys.argv[1]))
