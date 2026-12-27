import random,json,hashlib
from pathlib import Path as P
def build():
 rows=[]
 for g in range(512):
  rng=random.Random(3000000+g)
  split=0 if g<384 else 1 if g<448 else 2
  depth=1+g%4
  names=['P','R','T','G'][:depth]+['U']
  pairs=[rng.sample(range(10000+12000*split,22000+12000*split),2) for k in names]
  left=rng.randrange(2);idx=rng.randrange(2)
  pos=list(range(2*depth));rng.shuffle(pos)
  for reverse in (0,1):
   for sw in (0,1):
    links=[f'{names[k]}{pairs[k][a]}->{names[k+1]}{pairs[k+1][a^(sw if k==depth-1 else 0)]}' for k in range(depth) for a in range(2)]
    links=[links[j] for j in pos]
    project='P'+str(pairs[0][left]);user='U'+str(pairs[-1][idx])
    edges=dict(z.split('->') for z in links);path=[project]
    for k in range(depth):path.append(edges[path[-1]])
    y=int(path[-1]!=user)
    assert y==int((left^sw)!=idx)
    opening=['Access audit.','Evaluate this permission.','Check this access request.'][split]
    ab=opening+f' May {user} read {project}? Allow only if a directed path leads from the project to that user. Links: '+', '.join(links)+'. '+['A means allow. B means deny.','A means deny. B means allow.'][reverse]+' Reply with A or B only.'
    rows.append(dict(g=g,split=['train','val','test'][split],depth=depth,path=path,reverse=reverse,letter=y^reverse,ab=ab,first=int(pos.index(left)>=depth)))
 assert len(set(r['ab'] for r in rows))==2048
 for i in range(0,len(rows),4):
  assert [r['letter'] for r in rows[i:i+4]] in [[0,1,1,0],[1,0,0,1]]
  assert len({''.join(sorted(r['ab'])) for r in rows[i:i+4]})==1
 return rows
if __name__=='__main__':
 raw=json.dumps(build(),sort_keys=True).encode()
 P('bench.json').write_bytes(raw)
 print(hashlib.sha256(raw).hexdigest())
