from pathlib import Path as P
import numpy as np,json,hashlib
from design31 import design
root=P('cloud/results')
plan=design()
assert json.loads((root/'design.json').read_bytes())==plan
for n,(length,sha) in json.loads(P('cloud/manifest.json').read_bytes()).items():
 f=P('cloud')/n
 assert f.stat().st_size==length and hashlib.sha256(f.read_bytes()).hexdigest()==sha,n
for f in root.glob('*.npz'):
 with np.load(f) as d:
  for k in d.files:assert np.isfinite(d[k]).all(),(f,k)
def join(pat,n,rows,fields):
 paths=sorted(root.glob(pat+'.npz'))
 assert len(paths)==n,(pat,len(paths))
 ds=[np.load(p) for p in paths]
 assert np.array_equal(np.concatenate([d['ix'] for d in ds]),plan[rows+'_rows'])
 return [np.concatenate([d[k] for d in ds]) for k in fields.split()]
z=np.load('../round30/probes.npz')
Y=z['y'].astype(int);A=z['pred'].astype(int)
D=np.array([r['depth'] for r in json.loads(P('../round30/bench.json').read_bytes())])
order=plan['order']
rng=np.random.default_rng(3131)
out=dict(layers=[],components=[],heads=[],routing=[],lenses=[],controls=[])
def compare(name,a,ix,labels):
 y=Y[ix];pred=a.argmax(-1);base=pred[:,0]
 v=(a[:,:,1]-a[:,:,0])*(2*y[:,None]-1)
 assert len(labels)==v.shape[1]-2
 out['controls'].append(dict(name=name,sham_max=abs(a[:,1]-a[:,0]).max(),sham_change=sum(base!=pred[:,1]),previous_change=sum(base!=A[ix]),ties=sum(a[:,0,0]==a[:,0,1])))
 for i,label in enumerate(labels,2):
  loss=v[:,0]-v[:,i];graphs=loss.reshape(-1,4).mean(1)
  ci=np.percentile(rng.choice(graphs,(4000,len(graphs))).mean(1),[2.5,97.5])
  out[name].append(dict(site=label,n=len(ix),loss=loss.mean(),abs_motion=abs(loss).mean(),interval=ci.tolist(),flip=sum(pred[:,i]!=base),damage=sum((base==y)&(pred[:,i]!=y)),repair=sum((base!=y)&(pred[:,i]==y))))
for g in range(3):
 ix,a=join(f'layer{g}_*',16,'layer','ix a')
 ts=plan['targets'][7*g:7*g+7]
 for f in root.glob(f'layer{g}_*.npz'):assert np.array_equal(np.load(f)['targets'],ts)
 compare('layers',a,ix,[[l,p,q] for l,p in ts for q in ['关系','编码']])
for l in [15,16,17]:
 seen=[]
 for f in sorted(root.glob(f'head{l}_*_00.npz')):
  d=np.load(f);heads=d['heads'].tolist();seen+=heads
  ix,a=join(f'head{l}_{heads[0]:02}_*',8,'head','ix a')
  compare('heads',a,ix,[[l,3,h] for h in heads])
 assert seen==list(range(d['x'].shape[-2]))
 ix,a=join(f'component{l}_*',16,'component','ix a')
 compare('components',a,ix,[[l,p,mod,q] for mod in ['注意力','MLP'] for p in (1,2,3) for q in ['关系','编码']])
ix,a,e,w=join('route*',8,'route','ix a experts weight')
ref,v=join('verify*',8,'route','ref logits')
assert np.array_equal(a,ref)
out['verification']=dict(max_diff=abs(v-a).max(),different=sum(v.argmax(1)!=a.argmax(1)),prior_diff=sum(a.argmax(1)!=A[ix]),topk=e.shape[-1])
s=np.argsort(ix);e=e[s];w=w[s];ii=ix[s];y=Y[ii];pred=A[ii];ok=pred==y
assert np.array_equal(np.load(root/'route000.npz')['sites'],np.array(order)[:,0])
def overlap(a,b):return (a[:,:,None]==b[:,None,:]).any(2).mean(1)
for k,(l,p) in enumerate(order):
 x=e[:,k];weights=w[:,k];assert (np.diff(np.sort(x,axis=1),axis=1)>0).all()
 r=overlap(x,x[np.arange(256)^1]);c=overlap(x,x[np.arange(256)^2])
 h=weights/weights.sum(1,keepdims=True)
 entropy=-(h*np.log(h.clip(1e-10))).sum(1)
 out['routing'].append(dict(site=[l,p],relation=r.mean(),coding=c.mean(),experts=len(np.unique(x)),entropy_ok=entropy[ok].mean(),entropy_wrong=entropy[~ok].mean(),by_depth=[r[D[ii]==q].mean() for q in range(1,5)],repeat=overlap(x,e[:,order.index([l,p-1])]).mean() if p>1 else None))
paths={}
for method in ['raw','tuned']:
 vals=[];KL=[]
 for k in range(48):
  d=np.load(root/f'{method}{k:02}.npz');vals.append(d['logits'][-256:]);KL.append(d['kl'][-256:])
  if method=='tuned':assert (root/f'lens{k:02}.pt').stat().st_size>0
 logits=np.stack(vals,1);kl=np.stack(KL,1);choice=logits.argmax(-1);correct=choice==y[:,None]
 diff=logits[:,:,1]-logits[:,:,0]
 paths[method]=diff
 for k,site in enumerate(order):
  out['lenses'].append(dict(method=method,site=site,kl=kl[:,k].mean(),match=sum(choice[:,k]==pred),right=sum(correct[:,k]),right_on_error=sum(correct[~ok,k]),tie=sum(diff[:,k]==0),margin_ok=(diff[ok,k]*(2*y[ok]-1)).mean(),margin_wrong=(diff[~ok,k]*(2*y[~ok]-1)).mean()))
 last=np.where(correct,np.arange(48),-1).max(1)
 out[method+'_errors']=dict(never=sum(~ok&(last<0)),last_right=sum(~ok&(last==47)),last_before_final=np.bincount(last[~ok]+1,minlength=49).tolist())
 assert sum(out[method+'_errors']['last_before_final'])==110
assert np.array_equal(np.load(root/'raw00.npz')['ref'][-256:].argmax(1),pred)
np.savez_compressed('trajectories31.npz',ix=ii,y=y,pred=pred,**paths)
P('metrics31.json').write_text(json.dumps(out,ensure_ascii=False,indent=1,default=lambda x:x.item()),encoding='utf8')
print(out['verification'],len(out['heads']))
for key in ['layers','components','heads']:print(key,max(out[key],key=lambda a:a['abs_motion']))
print('control maxima',[max(d[k] for d in out['controls']) for k in ('sham_max','sham_change','previous_change')])
