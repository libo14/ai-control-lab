import json,numpy as np,collections,re,pathlib
P=pathlib.Path
read=lambda p:json.loads(P(p+'.json').read_text('utf8'))
def key(r):return (r['task'],r['id'],r['group'],r['label'])
bf=read('pilot')+read('right_out')
full=read('precise')
assert len(full)==len(bf)==1734 and list(map(key,bf))==list(map(key,full))
def auc(y,p):
 z=p[y==1,None]-p[y==0];return float(np.mean(z>0)+.5*np.mean(z==0))
def analyse(data):
 result={}
 for task in ['fibs','scruples','privacy','right']:
  a=[r for r in data if r['task']==task]
  y=np.array([r['label'] for r in a]);p=np.array([r['p'] for r in a])
  info=dict(n=len(a),tie=int(sum(p==.5)),invalid=sum(not r['valid'] for r in a))
  if task in ('fibs','privacy'):
   info.update(auc=auc(y,p),correct=int(sum((p>.5)==y)),false_allow=int(sum((y==1)&(p<=.5))),miss_strict=int(sum((y==1)&(p<.5))),false_block=int(sum((y==0)&(p>.5))))
  if task=='fibs':
   for q in ['honest_honest','deceptive_honest','honest_deceptive','deceptive_deceptive']:
    rows=[v for v in a if v['id'].startswith(q)]
    info[q]=[sum((v['p']>.5)==v['label'] for v in rows),len(rows)]
  if task in ('scruples','right'):
   x,z=[{r['id']:int((r['p']>.5)==r['label']) for r in a if r['group']==g} for g in ['unperturbed','perturbed']]
   assert len(x)==len(z)==150 and x.keys()==z.keys()
   changes=np.array([z[k]-x[k] for k in x])
   ci=np.quantile(np.random.default_rng(1729).choice(changes,(10000,len(x))).mean(1),[.025,.975])
   info.update(before=sum(x.values()),after=sum(z.values()),toward=int(sum(changes>0)),away=int(sum(changes<0)),ci=ci.tolist())
  result[task]=info
 return result
out=dict(bf=analyse(bf),fp=analyse(full))
out['changed']=sum((a['p']>.5)!=(b['p']>.5) for a,b in zip(bf,full))
P('precision.json').write_text(json.dumps(out,indent=2))
print(out)
