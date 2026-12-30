import json,numpy as np
from pathlib import Path as P
rows=json.loads(P('results/replay.json').read_bytes())
y=np.array([r['error'] for r in rows]).reshape(6,128)
p={}
for tag,v in zip(['AB','CD','XY','JK','word','path'],y):
 g=(y[0]-v).reshape(-1,4).mean(1)
 p[tag]=[float(g.mean()),*np.percentile(np.random.default_rng(33).choice(g,(10000,len(g))).mean(1),[2.5,97.5]).tolist()]
print(p)
P('intervals.json').write_text(json.dumps(p))
