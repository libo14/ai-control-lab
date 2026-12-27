"""Descriptive decoder transitions. Uses stored linear readouts, no tuned thresholds."""
import numpy as np,json
from pathlib import Path as P
def read(name):return json.loads(P(name).read_bytes())
sites=read('sites.json');order=sites['order'];z=np.load('probes.npz')
ids=[order.index([17,j]) for j in [1,2,3]]
def test(x):return x[1792:]
pred=test(z['pred']);y=test(z['y']);correct=y==pred
readouts=np.stack([test(z[str(i)+'_out'])[:,1]>=.5 for i in ids],axis=1)
ok=readouts==y[:,None]
rows=read('bench.json')[-256:]
groups=[]
for depth in range(5):
 mask=np.array([r['depth']==depth or not depth for r in rows])
 wrong=mask&~correct
 groups.append(dict(depth=depth,n=int(mask.sum()),model=int(correct[mask].sum()),each=ok[mask].sum(0).tolist(),errors=int(wrong.sum()),early_only=int(sum(wrong&ok[:,0]&~ok[:,2])),late_only=int(sum(wrong&~ok[:,0]&ok[:,2])),all_correct_readout=int(ok[wrong].all(1).sum())))
result=dict(by_depth=groups)
P('trajectory.json').write_bytes(json.dumps(result,indent=2).encode())
print(groups[0])
