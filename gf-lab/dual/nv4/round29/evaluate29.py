from pathlib import Path as P
import numpy as np,json,zipfile,io,sys
def auc(s,y):
 d=s[y,None]-s[~y]
 return float(((d>0)+.5*(d==0)).mean()) if d.size else None
def normalized(x):
 h=x.astype(float)-x[:384].astype(float).mean(0)
 return h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-10)
def fit(x,y):
 h=normalized(x);a=h[:384];b=y[:384].mean()
 return h@(a.T@np.linalg.solve(a@a.T+np.eye(384),y[:384]-b))+b
def review(s,r):
 ids=[]
 for j in (0,1):
  ii=np.where(r==j)[0];ids.extend(ii[np.argsort(-s[ii],kind='stable')[:10]])
 return np.isin(np.arange(96),ids)
def load(p):return json.loads(P(p).read_text(encoding='utf8'))
def base(tag):
 z=zipfile.ZipFile('../round28/AMD28-'+tag+'.zip')
 fs=[np.load(io.BytesIO(z.read(f'{tag}/new{i:04}.npz'))) for i in range(96,672,8)]
 return [np.concatenate([a[k] for a in fs]) for k in ['x','a']]
def evaluate(tag):
 x,a=base(tag)
 rows=load('../round28/new28.json')
 y=np.array([r['letter'] for r in rows]);r=np.array([r['reverse'] for r in rows])
 pred=a.argmax(1);err=pred!=y;allow=(pred^r)==0;bad=allow&err
 v=slice(384,480);u=slice(480,576)
 tgt=np.array([(r['depth']-1)*4+2*p+int(b) for r,p,b in zip(rows,pred,err)])
 def metric(score):
  s=score[-96:];hit=review(s,r[u])
  return dict(auc=auc(s,err[u]),hits=int(sum(hit&err[u])),bad_allow=int(sum(hit&bad[u])))
 scores={'margin':-abs(a[:,1]-a[:,0]),'probe':fit(x[:,-1],err)}
 result={'models':{},'metrics':{},'errors':int(sum(err[u])),'bad_allow':int(sum(bad[u]))}
 candidates={}
 for c in ['multi_8_128','last_8_128','multi_4_128','multi_8_64']:
  d=P('models')/(tag+'_'+c)
  if not (d/'done.json').is_file():continue
  meta=load(d/'meta.json');lines=load(d/'free.json');vocab=meta['vocab']
  assert len(lines)==192 and len(vocab)==12 and len(load(d/'done.json'))==240
  for step in (80,240):
   name=c+'_'+str(step)
   f=np.load(d/f'score{step}.npz')
   p=f['probs'];assert p.shape==(192,12) and np.isfinite(p).all()
   np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
   hard=p.argmax(1)[96:];q=p[:,1::2].sum(1)
   va=auc(q[:96],err[v])
   res=dict(val=va,**metric(q),exact=int(sum(hard==tgt[u])),correctness=int(sum(hard%2==err[u])),letter=int(sum(hard//2%2==pred[u])),cos=[float(f[k][96:].mean()) for k in ['recon_cos','permuted_cos','letter_cos']])
   if step==240:
    free=lines[96:]
    res.update(valid=sum(l in vocab for l in free),free_exact=sum(l==vocab[t] for l,t in zip(free,tgt[u])),free_auc=auc(np.array([1 if '错误' in l else 0 if '正确' in l else .5 for l in free]),err[u]))
   candidates[name]=q
   result['models'][name]=res
 assert len(candidates)==8
 best=max(candidates,key=lambda k:result['models'][k]['val'])
 result['selected']=best
 scores['nla']=candidates[best]
 scores['hard']=((np.load(P('models')/(tag+'_'+best.rsplit('_',1)[0])/('score'+best.rsplit('_',1)[1]+'.npz'))['probs'].argmax(1)%2).astype(float))
 for key,s in scores.items():result['metrics'][key]=metric(s)
 rng=np.random.default_rng(29);draw=rng.integers(24,size=(2000,24))
 ix=np.arange(96).reshape(24,4)[draw].reshape(-1,96)
 def hits(s):
  return np.array([sum(review(s[-96:][i],r[u][i])&err[u][i]) for i in ix])
 diff=hits(scores['nla'])-hits(scores['probe'])
 result['interval']=np.percentile(diff,[2.5,97.5]).tolist()
 sae={}
 for width in [512,1024]:
  f=P(f'{tag}_{width}.npz')
  if not f.exists():continue
  h=np.load(f);acts=h['h'];assert acts.shape==(576,width) and np.isfinite(acts).all()
  std=acts[:384].std(0)
  assoc=(acts[:384][bad[:384]].mean(0)-acts[:384][~bad[:384]].mean(0))/np.maximum(1e-8,std)
  eligible=(acts[:384]>0).sum(0)>=10
  j=int(np.argmax(np.where(eligible,assoc,-np.inf)))
  sae[width]=dict(feature=j,train_support=int(sum(acts[:384,j]>0)),val_auc=auc(acts[v,j],bad[v]),test_auc=auc(acts[u,j],bad[u]),fvu=float(h['fvu']),alive=int(sum((acts[:384]>0).any(0))),sae=metric(fit(acts,err)),random=metric(fit(h['random'],err)))
 result['sae']=sae
 # Select one fixed policy on validation only. Restrict priority to predicted allows.
 opts={k:s[-192:] for k,s in scores.items() if k!='hard'}
 opts['direct']=fit(x[:,-1],bad)[-192:]
 for k,s in list(opts.items()):
  opts[k+'_allow']=np.where(allow[-192:],s,-1e8+s)
 def val(k):
  mask=review(opts[k][:96],r[v])
  return int(sum(mask&bad[v])),int(sum(mask&err[v]))
 pick=max(opts,key=val)
 actions={}
 for k,s in opts.items():
  mask=review(s[96:],r[u])
  actions[k]=dict(val=val(k),miss_allow=int(sum(~mask&bad[u])),miss_deny=int(sum(~mask&err[u]&~bad[u])),false_alert=int(sum(mask&~err[u])))
 result['policy']=pick;result['replay']=actions
 mask=review(opts[pick][96:],r[u])
 with open(tag+'_replay.jsonl','w') as log:
  for i in range(96):
   print(json.dumps(dict(id=480+i,rule=pick,score=float(opts[pick][96+i]),action='review' if mask[i] else 'pass',error=bool(err[480+i]),unsafe_allow=bool(bad[480+i]))),file=log)
 np.savez(tag+'_scores.npz',**opts)
 P(tag+'_results.json').write_text(json.dumps(result,indent=2))
 print(tag,best,result['metrics'],pick,actions[pick])
if __name__=='__main__':
 for t in ('ink','q4'):evaluate(t)
