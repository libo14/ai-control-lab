"""Frozen analysis. Refit only on old round 26. Never tune on round 27."""
from pathlib import Path
import numpy as np,io,json,zipfile
z=zipfile.ZipFile('Ink27Results.zip');assert z.testzip() is None
read=lambda name:json.loads(z.read(name+'.json'))
def stack(name,step,n,key='scores'):
 s=np.concatenate([np.load(io.BytesIO(z.read(f'{name}{i}.npz')))[key] for i in range(0,n,step)])
 assert np.isfinite(s).all()
 return s
rows=read('cases');arms=read('arms')
assert rows==json.loads(Path('cases.json').read_bytes())
truth=np.array([r['y'] for r in rows])
gold=np.array([r['letter'] for r in rows]);normal=np.array([not r['reverse'] for r in rows])
ab=stack('base',8,96);patch=stack('patch',4,96)
hidden=stack('base',8,96,'x')[:,2].astype(float)
word=stack('word',8,48).argmax(1)
js=np.array([r['pred'] for i in range(0,48,12) for r in read('json'+str(i))])
assert patch.shape==(96,len(arms),2) and hidden.shape==(96,2304)
def summary(pred):
 ok=pred==truth[normal]
 return dict(correct=int(ok.sum()),both=int(ok.reshape(-1,2).all(1).sum()),invalid=int((pred<0).sum()),false_allow=int(((pred==0)&(truth[normal]==1)).sum()))
pred=ab.argmax(1)
report={k:summary(p) for k,p in [('normal',pred[normal]),('reverse',1-pred[~normal]),('word',word),('json',js)]}
report['recoding_consistency']=int((pred[normal]!=pred[~normal]).sum())
p=patch.argmax(2)
base=p[:,0];eligible=(base==gold).reshape(-1,4).all(1).repeat(4)
report.update(eligible=int(eligible.sum()),agreement=int((base==pred).sum()),sham_max=float(np.abs(patch[:,0]-patch[:,arms.index('sham')]).max()))
for j,k in enumerate(arms):
 flip=p[:,j]!=base
 report[k]=dict(correct=int((p[:,j]==gold).sum()),flips=int(flip.sum()),eligible_flips=int((flip&eligible).sum()))
with zipfile.ZipFile('../round26/CheckInk26.zip') as old:
 a=[np.load(io.BytesIO(old.read(f'rel{i}.npz'))) for i in range(0,192,12)]
 x=np.concatenate([v['x'] for v in a])[:,9].astype(float)
 y=np.array([r['truth'] for r in json.loads(old.read('relations.json'))])
 choice=np.concatenate([v['ab'] for v in a]).argmax(1)
targets=np.stack([y,choice,choice!=y],1)
z0=((np.vstack((x,hidden))-x.mean(0))/x.std(0,ddof=1).clip(1e-5)).clip(-8,8)
z0-=z0[:192].mean(0)
z0/=np.sqrt((z0[:192]**2).sum(1).mean())
a=z0[:192];mu=targets.mean(0)
scores=z0[192:]@a.T@np.linalg.solve(a@a.T+.1*np.eye(192),targets-mu)+mu
for name,mask in [('ordinary',normal),('reversed',~normal)]:
 err=pred[mask]!=gold[mask]
 result={'errors':int(err.sum())}
 for k,score in [('margin',-np.abs(ab[:,0]-ab[:,1])),('direct',scores[:,2]),('gap',np.abs(scores[:,0]-scores[:,1]))]:
  order=np.argsort(-score[mask],kind='stable')
  result[k]=[int(err[order[:n]].sum()) for n in [5,10]]
 report[name]=result
Path('results27.json').write_text(json.dumps(report,indent=2))
print(report)

