from pathlib import Path as P
import json,numpy as np,zipfile
r=P('cloud/results')
files=sorted(r.glob('layer2_*.npz'))
d=np.load(files[0])
i=d['targets'].tolist().index([17,3])
a=np.concatenate([np.load(x)['a'] for x in files]).argmax(2)
v=(a[:,[2+2*i,3+2*i]]!=a[:,0,None]).astype(int)
assert v.sum(0).tolist()==[13,46]
diff=(v[:,1]-v[:,0]).reshape(16,4).mean(1)
ci=np.percentile(np.random.default_rng(3105).choice(diff,(10000,16)).mean(1),[2.5,97.5])
steps=[]
for k in range(48):
 with zipfile.ZipFile(r/f'lens{k:02}.pt') as z:assert z.testzip() is None
 t=np.load(r/f'tuned{k:02}.npz')
 steps.append(int(t['step']))
 assert t['kl'][1536:1792].mean() <= np.load(r/f'raw{k:02}.npz')['kl'][1536:1792].mean()+1e-5
assert steps.count(0)==14
summary=dict(flip_delta=diff.mean(),graph_delta=diff.tolist(),ci=ci.tolist(),steps=steps)
P('audit31.json').write_text(json.dumps(summary,indent=1))
print(summary)
