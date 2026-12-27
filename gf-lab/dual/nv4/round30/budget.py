import numpy as np,json
from pathlib import Path as P
r=json.loads(P('bench.json').read_bytes())[-256:]
z=np.load('probes.npz');err=(z['y']!=z['pred'])[-256:]
groups=[np.where(np.array([v['reverse'] for v in r])==k)[0] for k in (0,1)]
site=json.loads(P('sites.json').read_bytes())['best']
curves={}
for k,s in [('gap',z['gap']),('frozen',z['frozen']),('new',z[str(site)+'_out'][:,0])]:
 score=s[-256:]
 order=[g[np.argsort(-score[g],kind='stable')] for g in groups]
 curves[k]=[0]+(np.cumsum(err[order[0]].astype(int)+err[order[1]].astype(int))).tolist()
 assert curves[k][-1]==int(sum(err))
assert curves['gap'][25]==28 and curves['frozen'][25]==27
P('budget.json').write_bytes(json.dumps(curves).encode())
print({k:[v[i] for i in (5,10,25,50,75,100)] for k,v in curves.items()})
