"""Rebuild the homepage examples from recorded logits with NumPy, offline."""
from pathlib import Path
import json, re, io, zipfile, sys
import numpy as np
root=Path(__file__).resolve().parent
repo=root.parents[3]
z=zipfile.ZipFile(root/'CheckInk26.zip')
assert z.testzip() is None
read=lambda k:json.loads(z.read(k+'.json'))
def batch(key,field,step):
 return np.concatenate([np.load(io.BytesIO(z.read(f'{key}{i}.npz')))[field] for i in range(144,192,step)])
ab=batch('rel','ab',12)
lens=batch('lens','lens',8)
patch=batch('patch','ab',4)
rows=read('relations')[144:]
ex=read('multiEval')['outputs'][24:]
assert len(rows)==len(ex)==len(ab)==48
assert np.max(lens[:,2,4])<.01
items=[]
for i,r in enumerate(rows):
 user,project=re.search(r'user (U\d+) read project (P\d+)',r['q']).groups()
 edges=dict(v.split('->') for v in r['table'].split(', '))
 route=[project]
 for _ in range(r['depth']):route.append(edges[route[-1]])
 assert (route[-1]!=user)==r['truth']
 items.append(dict(q=r['q'],group=r['g'],path=route,user=user,answer=int(ab[i].argmax()),ex=ex[i],truth=r['truth'],
  margin=[round(float(a-b),3) for a,b in lens[i,:,:2]],patch=patch[i,:4].argmax(1).tolist()))
assert sum(a['answer']==a['truth'] for a in items)==39
assert sum(a['patch'][0]!=a['patch'][3] for a in items)==32
data=json.dumps(items,ensure_ascii=False,separators=(',',':'))
html=repo/'index.html'
s=html.read_text(encoding='utf8')
start='<script id="records" type="application/json">'
old=s.split(start)[1].split('</script>')[0]
if '--write' in sys.argv:
 html.write_text(s.replace(start+old+'</script>',start+data+'</script>'),encoding='utf8')
else:assert json.loads(old)==items
print('OK: 24 pairs, 48 paths, 39 correct, 32 pass-3 flips')
print(items[-2:])
