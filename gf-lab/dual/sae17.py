import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,json,zipfile
from pathlib import Path
def run(tag):
 rng=np.random.default_rng(1729)
 z=zipfile.ZipFile('Dual17-'+tag+'.zip')
 with z.open(tag+'_hint.npy') as fp:x=np.load(fp).astype('f')
 a=json.loads(z.read(tag+'_pairs.json'))
 y=np.asarray([int(i['c']!=i['h']) for i in a])
 mu=x[:600].mean(0);x-=mu
 _,u=np.linalg.eigh(x[:600]@x[:600].T)
 basis=u[:,-128:].T@x[:600];basis/=np.linalg.norm(basis,axis=1,keepdims=True)
 b=x@basis.T;scale=np.sqrt((b[:600]**2).mean());b/=scale
 W=rng.normal(size=(128,512)).astype('f');W/=np.linalg.norm(W,axis=0)
 D=W.T.copy()
 def code(b,W):
  v=b@W;return np.where(v>=np.partition(v,-12,axis=1)[:,[-12]],v.clip(0),0)
 for i in range(1200):
  g=b[rng.choice(600,64,replace=False)]
  h=code(g,W);err=h@D-g;lr=(.025 if i<900 else .006)/64
  W-=lr*g.T@((err@D.T)*(h>0));D-=lr*h.T@err
  D/=np.linalg.norm(D,axis=1,keepdims=True)
 file=tag+'-sae17.npz';np.savez_compressed(file,mu=mu,basis=basis,scale=scale,W=W,D=D,k=12)
 p=np.load(file);h=code(x@p['basis'].T/p['scale'],p['W'])
 assert np.allclose(h,code(b,W))
 def fvu(r):return round(float(((x[600:]-r[600:]@basis*scale)**2).sum()/(x[600:]**2).sum()),5)
 def probe(v):
  v=v.astype(float)-v[:600].mean(0);v/=np.sqrt((v[:600]**2).sum(1).mean());t=v[:600];m=y[:600].mean()
  pred=v[600:]@t.T@np.linalg.solve(t@t.T+.1*np.eye(600),y[:600]-m)+m
  return int(((pred>.5)==y[600:]).sum())
 return dict(sae=fvu(h@p['D']),pca=fvu(b),active=int((h[:600]>0).any(0).sum()),hits=probe(h),dense=probe(b))
r={k:run(k) for k in ['mini','q4']};print(r);Path('sae17.json').write_text(json.dumps(r,indent=2))
