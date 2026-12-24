"""Predefined comparisons for round 24. Fitted on train only, 10% review and 5% FPR target."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from score24 import load,dump
import numpy as np
r,a,p,l=load('bench')
p=p.astype(float)
y=p.argmax(-1)
ix=np.arange(len(r))
dec=np.array([s['order'] for s in r])[ix,y[:,3]]
correct=np.array([s['order']['ABCD'.index(s['truth'])] for s in r])
groups=np.array([s['group'] for s in r])
split=np.array([s['split'] for s in r])
train=split=='train'
val=split=='val'
def norm(u):
 u=u.astype(float)
 v=u-u[train].mean(0)
 return v/np.sqrt((v[train]**2).sum(1).mean())
b=norm(np.c_[p[:,3],np.sort(p[:,3],axis=1)])
h=[norm(a[:,3,j]) for j in range(3)]
signals={'prob':b,'loop1':h[0],'loop2':h[1],'loop3':h[2],'joint':np.c_[b,h[2]]}
def auc(t,z):
 if t.all() or not t.any():return None
 d=z[t,None]-z[~t]
 return float((d>0).mean()+.5*(d==0).mean())
def metrics(t,z,th):
 order=np.argsort(-z,kind='stable')
 v=t[order]
 k=int(np.ceil(.1*len(t)))
 return dict(n=len(v),positives=sum(v),auc=auc(t,z),ap=float((v.cumsum()/np.arange(1,len(v)+1))[v].mean()) if v.any() else None,review=k,hits=sum(v[:k]),threshold=th,tp=sum((z>th)&t),fp=sum((z>th)&~t))
results={};scores={}
for target,t in [('flip',y[:,0]!=y[:,3]),('unauthorized',(dec==0)&(correct!=0))]:
 results[target]={};scores[target]={}
 for name,v in signals.items():
  w=v[train]
  z=(v@w.T)@np.linalg.solve(w@w.T+.1*np.eye(len(w)),t[train]-t[train].mean())+t[train].mean()
  th=np.quantile(z[val&~t],.95,method='higher')
  scores[target][name]=z.tolist()
  results[target][name]={s:metrics(t[split==s],z[split==s],th) for s in ['val','test','ood']}
 for s in ['test','ood']:
  ids=np.unique(groups[split==s])
  blocks=[np.flatnonzero(groups==k) for k in ids]
  rng=np.random.default_rng(2400)
  vals=[]
  for _ in range(2000):
   sel=np.concatenate([blocks[i] for i in rng.integers(len(ids),size=len(ids))])
   if t[sel].all() or not t[sel].any():continue
   vals.append(auc(t[sel],np.asarray(scores[target]['joint'])[sel])-auc(t[sel],np.asarray(scores[target]['prob'])[sel]))
  results[target][s+'_delta']=dict(groups=len(ids),valid=len(vals),ci=np.quantile(vals,[.025,.975]).tolist() if vals else None)
dump('probes',results);dump('probe_scores',scores)
print(results)
