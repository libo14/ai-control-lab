from pathlib import Path as P
import random,json,hashlib
def design():
 root=P('../round30') if P('../round30').is_dir() else P('../A10Round30')
 a=json.loads((root/'bench.json').read_bytes())
 assert hashlib.sha256((root/'bench.json').read_bytes()).hexdigest()=='d906d75b4ca2071f78c2f69626a9ff6bb9e8ee53fca66a7a506f211abdeb2c55'
 rng=random.Random(3100)
 ids=[]
 for k in range(1,5):
  groups=[j for j in range(1792,2048,4) if a[j]['depth']==k]
  rng.shuffle(groups);ids.append(groups)
 samples=[g+j for group in zip(*ids) for g in group for j in range(4)]
 assert sorted(samples)==list(range(1792,2048))
 return dict(seed=3100,layer_rows=samples[:64],head_rows=samples[:32],component_rows=samples[:64],route_rows=samples,order=json.loads((root/'scan/order.json').read_bytes()),targets=[[l,p] for p in [1,2,3] for l in range(12,18)]+[[l,1] for l in range(18,21)])
if __name__=='__main__':P('design31.json').write_text(json.dumps(design(),indent=1))
