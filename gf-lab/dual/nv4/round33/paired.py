import numpy as np,json
from pathlib import Path as P
r=P('results')
def tagdata(tag):
 fs=[np.load(r/f'{tag}_{i}.npz') for i in range(0,128,32)]
 return np.concatenate([d['a'] for d in fs]).argmax(1),np.concatenate([d['s'] for d in fs])[:,47,0]>.5
y=np.array([row['letter'] for row in json.loads(P('bench.json').read_bytes())])
def ci(diff):
 g=diff.reshape(-1,4).mean(1)
 return [float(g.mean()),*np.percentile(np.random.default_rng(33).choice(g,(10000,len(g))).mean(1),[2.5,97.5]).tolist()]
q={}
base,_=tagdata('AB')
for k in ('AB','CD','XY','JK','word','path'):
 m,a=tagdata(k)
 q[k]=dict(versus_AB=ci((m==y).astype(int)-(base==y)),versus_model=ci((a==y).astype(int)-(m==y)),model=int((m==y).sum()),probe=int((a==y).sum()))
print(q)
P('paired.json').write_text(json.dumps(q))
