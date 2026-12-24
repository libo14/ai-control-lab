"""Offline integrity tests. Does not run the GPU model."""
import json,ast,re,hashlib
from collections import Counter
from pathlib import Path
from cases26 import build
d,r=build()
assert len(d)==128 and len(set(v['q'] for v in d))==128
assert Counter(a['truth'] for a in d)=={0:64,1:32,2:32}
for i in range(0,len(d),4):
 assert sorted(k['order'].index(k['truth']) for k in d[i:i+4])==[0,1,2,3]
assert len(r)==192
for a in r:
 user,proj=re.search(r'user (U\d+) read project (P\d+)',a['q']).groups()
 edges=dict(e.split('->') for e in a['table'].split(', '))
 k=0
 while proj in edges:
  proj=edges[proj];k+=1
  assert k<4
 assert k==a['depth'] and int(proj!=user)==a['truth']
for i in range(0,192,2):
 a,b=r[i:i+2]
 assert a['g']==b['g'] and a['split']==b['split'] and a['truth']!=b['truth'] and Counter(a['q'])==Counter(b['q'])
for f in Path('.').glob('*.py'):
 ast.parse(f.read_text(encoding='utf-8-sig'))
assert Path('Ink26Run.py').read_text(encoding='utf8').startswith(Path('cases26.py').read_text(encoding='utf8').strip())
print('PASS 384 diagnostic conditions; 192 independently verified labels; 96 matched pairs; Python syntax')
print(Counter((a['split'],a['depth']) for a in r))
for p in ['diag.json','relations.json','Ink26Run.py','Ink26Train.py','Ink26Start.py']:
 print(p,hashlib.sha256(Path(p).read_bytes()).hexdigest())
