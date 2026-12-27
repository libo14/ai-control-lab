import sys,json,zipfile,hashlib,io
import numpy as np
from pathlib import Path as P
base=P.cwd()
def cat(tag,kind,key):
 fs=sorted((base/tag).glob(kind+'[0-9]*.npz'))
 data=[];ii=[]
 for p in fs:
  with np.load(p) as w:
   ii.extend(w['ix'].tolist())
   data.append(w[key])
 assert sorted(ii)==(list(range(96,672)) if kind=='new' else list(range(96)))
 return np.concatenate(data)[np.argsort(ii)]
def as16(x):
 assert x.dtype==np.float32 and np.isfinite(x).all()
 raw=x.view(np.uint32)
 assert not np.any(raw&65535)
 return (raw>>16).astype('<u2')
def compact(tag):
 p=base/tag
 assert (p/'summary.json').exists()
 target=base.parent/('Evidence28-'+tag+'.zip')
 temp=target.with_suffix('.tmp')
 m={}
 def put(n,b):
  z.writestr(n,b);m[n]=hashlib.sha256(b).hexdigest()
 def write(n,**kw):
  f=io.BytesIO();np.savez(f,**kw);put(n+'.npz',f.getvalue())
 with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for pattern in ['*.json','*.jsonl','patch*.npz','*Probe*.npz','probe*.npz','letter*.npz','risks.npz','features*.npz']:
   for file in sorted(p.glob(pattern)):
    if file.name not in m:put(file.name,file.read_bytes())
  for name in ['old28.json','new28.json','collect2.py','av2.py','sae2.py','evaluate28.py','compact28.py']:put(name,(base/name).read_bytes())
  for name in ['fix','order','dyn','one','rep','single','new']:
   kw={k:cat(tag,name,k) for k in ['a','length']}
   if name=='dyn' and tag=='ink':kw['bf']=as16(cat(tag,name,'x'))
   if name=='new' and tag!='q4':kw['bf']=as16(cat(tag,name,'x'))
   if name=='new' and tag=='q4' and json.load(open(p/'parity.json'))['route']:kw['router']=cat(tag,name,'router')
   write('extract_'+name,**kw)
  for mode in ('last','multi'):
   for k in ['generated','perm','empty','gold']:
    v=np.load(p/('av'+mode+k+'.npz'))['recon']
    assert np.isfinite(v).all()
  z.writestr('manifest.json',json.dumps(m,indent=1))
 with zipfile.ZipFile(temp) as z:
  for name,h in m.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
 temp.replace(target)
 print(tag,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
 if tag=='q4':
  x=as16(cat(tag,'new','x'))
  for i,y in enumerate(np.array_split(x,2)):
   file=base.parent/f'Vectors28-{i}.npz'
   np.savez_compressed(file,bf=y);print(i,file.stat().st_size,hashlib.sha256(file.read_bytes()).hexdigest())
for t in sys.argv[1:]:compact(t)
