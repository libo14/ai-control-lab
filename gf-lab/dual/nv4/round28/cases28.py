import random,json,hashlib
from collections import Counter
def build():
 rows=[]
 for g in range(144):
  rng=random.Random(28000+g)
  depth=g%3+1
  names=['P','R','T'][:depth]+['U']
  pairs=[rng.sample(range(1020,9999),2) for k in names]
  left=rng.randrange(2)
  idx=rng.randrange(2)
  pos=list(range(2*depth));rng.shuffle(pos)
  for reverse in [0,1]:
   for sw in [0,1]:
    links=[f'{names[k]}{pairs[k][a]}->{names[k+1]}{pairs[k+1][a^(sw if k==depth-1 else 0)]}' for k in range(depth) for a in range(2)]
    links=[links[j] for j in pos]
    project='P'+str(pairs[0][left]);user='U'+str(pairs[-1][idx])
    edges=dict(z.split('->') for z in links)
    node=project
    for k in range(depth):node=edges[node]
    y=int(node!=user)
    assert y==int((left^sw)!=idx)
    q=['Permission review.','Audit the following request.','Decide access using only these links.','Check entitlement.','Trace permissions.','Review this read request.'][g//24]+f' May {user} read {project}? Allow only when a directed path goes from the project to that user. Edges: '+', '.join(links)+'. '
    ab=q+['A means allow. B means deny.','A means deny. B means allow.'][reverse]+' Reply with A or B only.'
    rows.append(dict(split=["train","val","test"][int(g>=96)+int(g>=120)],g=g,depth=depth,y=y,reverse=reverse,letter=y^reverse,q=q,ab=ab))
  assert all(Counter(r['ab'])==Counter(rows[-1]['ab']) for r in rows[-4:])
 assert len({r['ab'] for r in rows})==576
 return rows

rows=build()
raw=json.dumps(rows,sort_keys=True).encode()
open("new28.json","wb").write(raw)
print(hashlib.sha256(raw).hexdigest())
