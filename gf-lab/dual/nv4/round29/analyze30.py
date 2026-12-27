"""Paired analysis for round 29. Fixed batches isolate device comparisons.
Every causal contrast uses the control in the same expanded batch."""
import json,numpy as np,zipfile,io
from pathlib import Path as P
d=P('restore_ink')
z=zipfile.ZipFile('../round28/AMD28-ink.zip')
def read(k):return np.load(io.BytesIO(z.read('ink/'+k+'.npz')))
def amd(k):return np.concatenate([read(f'new{i:04}')[k] for i in range(576,672,8)])
def get(g,k):return np.concatenate([np.load(d/f'{g}{i:02}.npz')[k] for i in range(0,96,8)])
rows=json.loads(z.read('new28.json'))[-96:]
truth=np.array([r['letter'] for r in rows])
rev=np.array([r['reverse'] for r in rows])
graphs=np.array([r['g'] for r in rows])
assert len(set(graphs))==24 and np.array_equal(np.unique(graphs,return_counts=True)[1],np.full(24,4))
for change in (1,2):
 idx=np.arange(96)^change
 assert np.array_equal(truth[idx],1-truth) and np.array_equal(graphs,graphs[idx])
 assert np.array_equal(rev[idx],rev if change==1 else 1-rev)
def label(a):return a.argmax(1)
def margin(a):return (a[:,1]-a[:,0]).astype(float)
def auc(s,y):
 diff=s[y,None]-s[~y]
 return float(((diff>0)+.5*(diff==0)).mean())
def hits(s,y):
 return [int(sum(y[ix[np.argsort(-s[ix],kind='stable')[:10]]])) for ix in [np.where(rev==k)[0] for k in [0,1]]]
fixed=get('base','a');orig=amd('a');control=get('control','a')
x=get('base','x');u=amd('x');v=get('control','x')
ok=label(control)==truth
sample=np.random.default_rng(29).integers(0,24,(5000,24))
def ci(delta):
 sums=delta.reshape(24,4).sum(1)
 return np.quantile(sums[sample].sum(1),[.025,.975]).tolist()
out={'systems':{},'effects':[]}
for name,y,h in [('A10',fixed,x),('AMD',orig,u),('A10 expanded',control,v)]:
 pred=label(y);err=pred!=truth
 measure=dict(correct=int(sum(~err)),ties=int(sum(margin(y)==0)),wrong_allow=int(sum(err&((pred^rev)==0))),graphs=int(sum((~err).reshape(-1,4).all(1))),metrics=[])
 for j in range(3):
  model=read('probe'+str(j))
  val=h[:,j]-model['mu'];s=val/np.maximum(1e-9,np.linalg.norm(val,axis=1,keepdims=True))@model['w']+model['c']
  measure['metrics'].append([auc(s,err),hits(s,err)])
 measure['margin']=[auc(-abs(margin(y)),err),hits(-abs(margin(y)),err)]
 out['systems'][name]=measure
delta=(label(fixed)==truth).astype(int)-(label(orig)==truth).astype(int)
out['fixed']={'gained':int(sum(delta>0)),'lost':int(sum(delta<0)),'ci':ci(delta),'both_ties_excluded_flips':int(sum((delta!=0)&(margin(orig)!=0)&(margin(fixed)!=0)))}
for j in range(3):
 sham=get('loop','sham'+str(j))
 for arm in ['sham','relation','code']:
  y=get('loop',arm+str(j))
  gain=(label(y)==truth).astype(int)-ok.astype(int)
  out['effects'].append(dict(loop=j+1,arm=arm,flips=int(sum(label(y)!=label(control))),lost=int(sum(gain<0)),gained=int(sum(gain>0)),ci=ci(gain),mad=float(abs(margin(y)-margin(control)).mean()),vs_sham=int(sum(label(y)!=label(sham)))))
out['case_ids']=[i+480 for i in range(96) if label(fixed)[i]!=label(orig)[i]]
effect_labels={str(e['loop'])+'_'+e['arm']:label(get('loop',e['arm']+str(e['loop']-1))) for e in out['effects']}
with open('cases30.jsonl','w') as f:
 for i,r in enumerate(rows):
  print(json.dumps(dict(id=480+i,graph=r['g'],depth=r['depth'],reverse=r['reverse'],label=r['letter'],a10=label(fixed)[i].item(),amd=label(orig)[i].item(),a10_gap=margin(fixed)[i],amd_gap=margin(orig)[i],control=label(control)[i].item(),effects={k:int(arr[i]) for k,arr in effect_labels.items()})),file=f)
P('analysis30.json').write_text(json.dumps(out,indent=2))
