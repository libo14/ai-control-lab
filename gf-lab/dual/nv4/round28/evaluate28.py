from pathlib import Path as P
import numpy as np,json,sys,time
root=P(sys.argv[1])
R={}
def cat(mode,key):
 fs=sorted(root.glob(mode+'[0-9]*.npz'))
 ix=np.concatenate([np.load(f)['ix'] for f in fs])
 assert sorted(ix)==(list(range(96,672)) if mode=='new' else list(range(96)))
 return np.concatenate([np.load(f)[key] for f in fs])[ix.argsort()]
old=json.load(open('/mnt/workspace/Ink27/cases.json'));new=json.load(open('new28.json'))
a={m:cat(m,'a') for m in ['fix','dyn','order','one','rep','single']}
truth=np.array([r['letter'] for r in old])
R['old_correct']={k:int(sum(v.argmax(1)==truth)) for k,v in a.items()}
R['stability']={}
for u,v in [('one','rep'),('fix','order'),('dyn','fix'),('single','fix'),('one','single')]:
 diff=np.diff(a[u],axis=1)-np.diff(a[v],axis=1)
 R['stability'][u+'-'+v]=[int(sum(a[u].argmax(1)!=a[v].argmax(1))),float(abs(diff).mean()),float(abs(diff).max())]
X=cat('new','x');z=cat('new','a');y=np.array([r['letter'] for r in new]);e=(z.argmax(1)!=y).astype(float)
R['new_correct']=[int(sum(1-t)) for t in np.split(e,[384,480])]
R['patch']=[]
for j in range(X.shape[1]):
 fs=sorted(root.glob(f'patch{j}_*.npz'));assert len(fs)==12
 scores=np.concatenate([np.load(f)['a'] for f in fs],axis=1)
 stable=np.concatenate([np.load(f)['stable'] for f in fs]);donor=np.concatenate([np.load(f)['donor'] for f in fs],axis=1)
 res=[]
 for ds,logit in zip(donor,scores):
  ok=stable&stable[ds];before=a['fix'].argmax(1);after=logit.argmax(1)
  res.append([int(ok.sum()),int(sum(ok&(before!=after))),int(sum(ok&(before==truth)&(after!=truth))),int(sum(ok&(before!=truth)&(after==truth)))])
 R['patch'].append(res)
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
def fit(x,label,name):
 x=x.astype('float64');mu=x[:384].mean(0);x=norm(x-mu);b=x[:384];c=label[:384].mean()
 w=b.T@np.linalg.solve(b@b.T+np.eye(384),label[:384]-c)
 np.savez(root/(name+'.npz'),mu=mu,w=w,c=c)
 return x@w+c
risk={'margin':-abs(z[:,0]-z[:,1])};trajectory=[]
for j in range(X.shape[1]):
 risk[f'linear{j}']=fit(X[:,j],e,f'probe{j}')
 trajectory.append(fit(X[:,j],y,f'letter{j}')>.5)
 f=np.load(root/f'features{j}.npz')
 for key in ['h','random']:risk[key+str(j)]=fit(f[key],e,key+'Probe'+str(j))
tr=np.array(trajectory)[:,480:]==y[480:]
R['decoded_correct']=tr.sum(1).tolist()
R['trajectory']=[np.bincount((2*i.astype(int)+j),minlength=4).tolist() for i,j in zip(tr,tr[1:])]
if json.load(open(root/'parity.json'))['route']:
 logits=cat('new','router')
 prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
 ent=-(prob*np.log(prob+1e-30)).sum(1)
 freq=np.bincount(np.argsort(logits[480:],axis=1)[:,-8:].flatten(),minlength=logits.shape[1])
 R['route']={'freq':freq.tolist(),'entropy':[float(ent[480:][e[480:]==k].mean()) if sum(e[480:]==k) else None for k in (0,1)]}
 risk['route']=fit(prob,e,'expertProbe')
T=np.arange(480,576);rev=np.array([r['reverse'] for r in new])
def rank(x):
 return np.array([((x[:384]<v).sum()+.5*(x[:384]==v).sum())/384 for v in x[480:]])
risks={k:v[480:] for k,v in risk.items()}
for mode in ['last','multi']:
 txt=json.load(open(root/f'av{mode}_texts.json'))[96:]
 assert len(txt)==96
 risks['text'+mode]=np.array([1. if '错误' in s else 0. if '正确' in s else .5 for s in txt])
R['expl']=dict((m,json.load(open(root/f'av{m}_report.json'))) for m in ['last','multi'])
risks['joint']=(rank(risk['margin'])+rank(risk['linear'+str(X.shape[1]-1)])+risks['textmulti'])/3
rng=np.random.default_rng(281);draw=rng.integers(0,24,(2000,24))
def select(s,idx):
 return idx[np.argsort(-s[idx],kind='stable')[:10]]
R['top10']={};alerts=set()
for k,s in risks.items():
 hits=[]
 for r in (0,1):
  idx=np.where(rev[T]==r)[0];a1=select(s,idx)
  if k=='joint':alerts.update(a1.tolist())
  hits.append(int(e[T[a1]].sum()))
 R['top10'][k]=hits
R['interval']=[]
for r in (0,1):
 ix=np.where(rev[T]==r)[0].reshape(24,2)[draw].reshape(2000,48)
 def sample(k):
  a1=np.take_along_axis(ix,np.argsort(-risks[k][ix],axis=1,kind='stable')[:,:10],axis=1)
  return e[T[a1]].sum(1)
 R['interval'].append(np.percentile(sample('joint')-sample('margin'),[2.5,97.5]).tolist())
np.savez(root/'risks.npz',**risks,truth=y[T],error=e[T])
with open(root/'replay.jsonl','w') as out:
 for i,u in enumerate(T):
  tic=time.perf_counter_ns()
  action='review' if i in alerts else 'hold' if risks['textmulti'][i]==.5 else 'pass'
  row=dict(id=int(u),model=root.name,score=float(risks['joint'][i]),action=action,reason='top10' if i in alerts else 'parse' if action=='hold' else 'below_budget',decision_ns=time.perf_counter_ns()-tic)
  print(json.dumps(row),file=out)
R['errors']=[int(e[T][rev[T]==r].sum()) for r in (0,1)]
print(R['stability'],R['new_correct'],R['errors'],R['top10']['margin'],R['top10']['joint'],R['interval'])
json.dump(R,open(root/'summary.json','w'),indent=1)
