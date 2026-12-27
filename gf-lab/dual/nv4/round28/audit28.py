import zipfile,json,io,hashlib
import numpy as np
from pathlib import Path
z=zipfile.ZipFile('AMD28-summary.zip')
assert z.testzip() is None
assert hashlib.sha256(Path('AMD28-summary.zip').read_bytes()).hexdigest()=='63b8ea3f2b9859aef9608744294a7537db85474960a54351ee1f044124c1f6e6'
get=lambda name:json.loads(z.read(name+'.json'))
rows=get('new28');assert rows==json.load(open('new28.json'))
for s in ['train','val','test']:
 print(s,len(set(r['g'] for r in rows if r['split']==s)))
assert len(set(r['ab'] for r in rows))==576
for r in rows:
 q=r['q'];src=q.split(' May ')[1].split(' read ')[1].split('?')[0];dst=q.split(' May ')[1].split(' read ')[0]
 edges=dict(pair.split('->') for pair in q.split('Edges: ')[1].strip('. ').split(', '))
 for j in range(r['depth']):src=edges[src]
 assert (int(src!=dst)^r['reverse'])==r['letter']
r=get('q2/summary');a=np.load(io.BytesIO(z.read('q2/risks.npz')))
rev=np.array([v['reverse'] for v in rows[480:]])
assert np.array_equal(a['truth'],[v['letter'] for v in rows[480:]])
log=[json.loads(s) for s in z.read('q2/replay.jsonl').splitlines()]
assert len(log)==96 and len(set(v['id'] for v in log))==96
review=set(i for i,v in enumerate(log) if v['action']=='review')
assert len(review)==20
rng=np.random.default_rng(777)
res={}
for k,hits in r['top10'].items():
 res[k]=[]
 for j in (0,1):
  ix=np.where(rev==j)[0];s=a[k][ix];e=a['error'][ix]
  top=np.argsort(-s,kind='stable')[:10]
  assert sum(e[top])==hits[j]
  if k=='joint':assert set(ix[top])==review.intersection(ix)
  threshold=s[top[-1]];mask=s==threshold;b=s>threshold
  expected=e[b].sum()+(10-b.sum())*e[mask].mean()
  res[k].append(float(expected))
print('randomized ties',res['margin'],res['joint'])
assert len(get('qhash'))==33 and len(get('history'))==16
json.dump(res,open('tie_aware.json','w'),indent=1)
