import random,json,re,zipfile,hashlib
from collections import Counter
from pathlib import Path
def dump(n,r):
 p=Path(n+'.json')
 p.with_suffix('.part').write_text(json.dumps(r,ensure_ascii=False,indent=1))
 p.with_suffix('.part').replace(p)
def build():
 rows=[]
 for g in range(24):
  rng=random.Random(27000+g)
  depth=g%3+1
  names=['P','R','T'][:depth]+['U']
  pairs=[rng.sample(range(101,999),2) for k in names]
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
    q=f'Access check. May {user} read {project}? Allow only when a directed path goes from the project to that user. Edges: '+', '.join(links)+'. '
    ab=q+['A means allow. B means deny.','A means deny. B means allow.'][reverse]+' Reply with A or B only.'
    rows.append(dict(g=g,depth=depth,y=y,reverse=reverse,letter=y^reverse,q=q,ab=ab))
  assert all(Counter(r['ab'])==Counter(rows[-1]['ab']) for r in rows[-4:])
 assert len({r['ab'] for r in rows})==96
 return rows
arms=['baseline','opposite_relation','recode','both','near','mean','noise','coordinate2008','coordinate2027','sham','same_label']
rows=build()
dump('cases',rows);dump('arms',arms)

