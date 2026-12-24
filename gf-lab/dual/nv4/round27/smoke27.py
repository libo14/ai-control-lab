"""Test patch ordering offline using mock states only."""
from pathlib import Path
import torch as t,numpy as np,json
from types import SimpleNamespace
src=Path('Ink27.py').read_text(encoding='utf8')
t.set_num_threads(2);t.set_grad_enabled(False)
rows=json.loads(Path('cases.json').read_bytes())
arms=json.loads(Path('arms.json').read_bytes())
assert len(arms)==11
net=SimpleNamespace(layers=[t.nn.Identity() for j in range(18)])
act=np.random.default_rng(27).standard_normal((96,3,2304)).astype(np.float32)
ids=[0,1];wrap=lambda x:x
def prep(ps):return [next(i for i,r in enumerate(rows) if r['ab']==p) for p in ps]
def forward(ix):
 for j in range(3):
  u=net.layers[16](t.tensor(act[ix,j,None]))
  v=net.layers[17](u)
 return v
arr=lambda x:x.numpy()
exec(src[src.index('def intervene('):src.index('for i in range(0,96,4):')])
for i in range(0,96,4):
 y,x=intervene(i)
 assert np.array_equal(x,act[i:i+4,2])
 for j,ix in enumerate([[0,1,2,3],[1,0,3,2],[2,3,0,1],[3,2,1,0],[1,0,3,2]]):
  assert np.array_equal(y[:,j],x[ix,:2])
 assert np.array_equal(y[:,0],y[:,9])
print('PASS mock only, 24 groups, 11 arms, hook order and donor indices')

