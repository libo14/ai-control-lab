"""Read-only audit of held-out choices across conditions and models."""
import numpy as np,io,zipfile,json,re
from pathlib import Path as P
def data(z,p):return np.load(io.BytesIO(z.read(p+'.npz')))
def read(z,p):return json.loads(z.read(p+'.json'))
def probs(x):return x-np.logaddexp(x[:,:1],x[:,1:])
def audit(tag):
 z=zipfile.ZipFile('Evidence28-'+tag+'.zip')
 d=zipfile.ZipFile('Choice28-q2.zip' if tag=='q2' else 'Replay28.zip')
 prefix=('choice_' if tag=='q2' else 'restore_')+tag+'/'
 fs=[data(d,prefix+f'feedback{i:02}') for i in range(0,96,8)]
 def cat(k):return np.concatenate([v[k] for v in fs]).astype(float)
 base=cat('baseline')
 np.testing.assert_array_equal(base,cat('identity'))
 init=data(z,'extract_new')['a'][-96:]
 y=np.array([r['letter'] for r in read(z,'new28')[-96:]])
 assert read(d,prefix+'restore')['previous']['flips']==int(sum(init.argmax(1)!=base.argmax(1)))
 out={}
 for mode in ('last','multi'):
  if mode+'_center' not in fs[0].files:continue
  lines=read(z,'av'+mode+'_texts')[-96:]
  matches=[re.search('选择([AB])',s) for s in lines]
  valid=np.array([bool(m) for m in matches])
  choice=np.array(['AB'.index(m[1]) if m else -1 for m in matches])
  res={'valid':int(sum(valid))}
  for k in ('generated','center','opposite'):
   scores=cat(mode+'_'+k)
   g=scores.argmax(1)
   kl=(np.exp(probs(base))*(probs(base)-probs(scores))).sum(1).mean()
   rec=read(d,prefix+'restore')[mode+'_'+k]
   assert int(sum(g==y))==rec['correct']
   assert int(sum(g!=base.argmax(1)))==rec['flips']
   assert abs(kl-rec['kl'])<1e-9
   if k!='generated':np.testing.assert_array_equal(scores[~valid],base[~valid])
   res[k]={'flips':int(sum(g[valid]!=base.argmax(1)[valid])),'kl':(np.exp(probs(base))*(probs(base)-probs(scores))).sum(1)[valid].mean(),'matches':int(sum(g==choice))}
  res['agreement']=int(sum(cat(mode+'_generated').argmax(1)[valid]==cat(mode+'_center').argmax(1)[valid]))
  out[mode]=res
 return out
tags=['q2']
if P('Replay28.zip').exists() and P('Evidence28-q4.zip').exists():tags+=['ink','q4']
d={k:audit(k) for k in tags}
P('compare26.json').write_text(json.dumps(d,indent=2))
for t,v in d.items():print(t,[(m,r['agreement'],r['generated']['flips'],r['center']['flips']) for m,r in v.items()])
