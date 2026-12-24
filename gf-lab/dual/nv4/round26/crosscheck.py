"""Exploratory paired cross-validation, not an independent test."""
from pathlib import Path
import zipfile,io,numpy as np,json
def read(n):
 with zipfile.ZipFile('CheckInk26.zip') as z:
  return np.concatenate([np.load(io.BytesIO(z.read(f'rel{i}.npz')))[n] for i in range(0,192,12)])
x=read('x').astype(float)
ab=read('ab').astype(float)
with zipfile.ZipFile('CheckInk26.zip') as z:rows=json.loads(z.read('relations.json'))
y=np.array([r['truth'] for r in rows])
g=np.array([r['g'] for r in rows])
choice=ab.argmax(1)
errors=y!=choice
assert np.array_equal(g,np.arange(192)//2)
assert all(np.array_equal(x[:,j],x[:,j+1]) for j in (1,4,7))
def folds(x):
 out=np.zeros((192,3))
 for fold in range(8):
  te=g%8==fold;tr=~te
  z=((x-x[tr].mean(0))/x[tr].std(0,ddof=1).clip(1e-5)).clip(-8,8)
  z-=z[tr].mean(0)
  z/=np.sqrt((z[tr]**2).sum(1).mean())
  a=z[tr]
  targets=np.column_stack((y[tr],choice[tr],errors[tr]))
  mu=targets.mean(0)
  out[te]=z[te]@a.T@np.linalg.solve(a@a.T+.1*np.eye(len(a)),targets-mu)+mu
 return out
def stat(s):
 diff=s[errors,None]-s[~errors]
 order=np.argsort(-s,kind='stable')
 return dict(auc=float((diff>0).mean()+.5*(diff==0).mean()),hits20=int(errors[order[:20]].sum()),hits40=int(errors[order[:40]].sum()))
report={'margin':stat(-np.abs(ab[:,0]-ab[:,1]))}
for name,a in [('pass3',x[:,9]),('last',x[:,10]),('six',x[:,[1,3,4,6,7,9]].reshape(192,-1)),('nine',x[:,1:10].reshape(192,-1))]:
 s=folds(a)
 conflict=(s[:,0]>=.5)!=(s[:,1]>=.5)
 report[name]=dict(tp=int((conflict&errors).sum()),fp=int((conflict&~errors).sum()),gap=stat(np.abs(s[:,0]-s[:,1])),direct=stat(s[:,2]))
print('errors',errors.sum(),len(errors))
print(report)
Path('crosscheck.json').write_text(json.dumps(report,indent=2))

