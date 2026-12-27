import zipfile,json,hashlib,io,numpy as np
from pathlib import Path as P
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary={}
for tag,expected in [('q4','f35427571c9cd7160b83f25fdd5d587f7d93ce8cf531fbe2b7339d5bc1240cab'),('ink','0eb074aff5a90381c2f929c743e12ef79c588626eb270842408d2fc64709a28a')]:
 p=P('AMD28-'+tag+'.zip')
 assert digest(p)==expected
 with zipfile.ZipFile(p) as z:
  m=json.loads(z.read('sha256.json'))
  assert sorted(z.namelist())==sorted([*m,'sha256.json'])
  for f,h in m.items():assert hashlib.sha256(z.read(f)).hexdigest()==h
  for mode in ('last','multi'):
   with zipfile.ZipFile(io.BytesIO(z.read(tag+'/av'+mode+'.pt'))) as ck:assert ck.testzip() is None
  fs=sorted(f for f in m if f.startswith(tag+'/new') and f.endswith('.npz'))
  a=[np.load(io.BytesIO(z.read(f))) for f in fs]
  assert np.array_equal(np.concatenate([f['ix'] for f in a]),np.arange(96,672))
  x=np.concatenate([f['x'] for f in a]);assert np.isfinite(x).all()
  summary[tag]=dict(path=p.name,sha256=expected,bytes=p.stat().st_size,members=len(m),activation_shape=list(x.shape),checkpoints=[f for f in m if f.endswith(('.pt','.safetensors'))])
  print(tag,len(m),x.shape)
extra=P('Extra28-q4.zip')
assert digest(extra)=='30919c4e92d5028eefe515ba8ff10b7382537b2bb3d71c3757dbd75b7880a112'
summary['extra_q4']={'path':extra.name,'sha256':digest(extra),'activation_shape':json.loads(P('crosscheck26.json').read_text())['q4']['shape']}
P('local_verified26.json').write_text(json.dumps(summary,indent=2))
with zipfile.ZipFile('AMD28-q4.zip') as z:
 updated=z.read('inject28.py').decode()
 newinj=updated.replace('for m in matches));continue','for m in matches))').replace("index(m[1]) for m in matches","index(m[1]) if m else 0 for m in matches").replace("sources[mode+'_center']=centers[letter]","valid=np.array([bool(x) for x in matches])[:,None]\n sources[mode+'_center']=np.where(valid,centers[letter],states[:,-1])").replace("sources[mode+'_opposite']=centers[1-letter]","sources[mode+'_opposite']=np.where(valid,centers[1-letter],states[:,-1])")
 compile(newinj,'inject28.py','exec')
 assert newinj.count('np.where(valid')==2
 P('inject28_final26.py').write_bytes(newinj.encode())
with P('SHA256-28.txt').open('w',encoding='utf8') as f:
 for p in sorted(P('.').iterdir()):
  if p.suffix in ['.zip','.npz','.json','.py'] and p.is_file():print(digest(p),p.name,sep='  ',file=f)

