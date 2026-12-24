import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import json,numpy as np
from pathlib import Path
p=Path('../batch23')
def get(k):
 return np.concatenate([np.load(f)['a'][1::2,-1] for f in sorted(p.glob(k+'*.npz'))])
tr=np.load(p/'amd.npy')[:600]
x=np.concatenate([tr,get('hint'),get('safe')])
mu=tr.mean(0)
x-=mu
_,u=np.linalg.eigh(x[:600]@x[:600].T)
basis=u[:,-128:].T@x[:600]
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
b=x@basis.T
scale=np.sqrt((b[:600]**2).mean())
b/=scale
rng=np.random.default_rng(24)
W=rng.normal(size=(128,512)).astype('f')
W/=np.linalg.norm(W,axis=0)
D=W.T.copy()
def code(b):
 v=b@W
 return np.where(v>=np.partition(v,-12,axis=1)[:,[-12]],v.clip(0),0)
for i in range(1200):
 g=b[rng.choice(600,64,replace=False)]
 h=code(g)
 err=(h@D-g)/64
 W-=.004*g.T@((err@D.T)*(h>0))
 D-=.004*h.T@err
 D/=np.linalg.norm(D,axis=1,keepdims=True)
z=code(b)
np.savez('legacy_sae.npz',W=W,D=D,basis=basis,scale=scale,mu=mu)
result={}
for k,s in [('train',slice(600)),('hint',slice(600,876)),('approval',slice(876,None))]:
 def fve(y):return float(1-((x[s]-y)**2).sum()/(x[s]**2).sum())
 result[k]=dict(n=len(x[s]),active=int((z[s].max(0)>0).sum()),l0=float((z[s]>0).sum(1).mean()),sae=fve(z[s]@D@basis*scale),pca12=fve(b[s,-12:]@basis[-12:]*scale),pca128=fve(b[s]@basis*scale),drift=float(np.linalg.norm(x[s].mean(0))))
print(result)
Path('legacy.json').write_text(json.dumps(result,indent=2))
