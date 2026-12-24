from pathlib import Path
import hashlib,zipfile
files=[p for p in Path('.').iterdir() if p.suffix in ['.json','.npz','.npy','.py','.sh','.log','.safetensors','.pt','.sha256'] and p.name not in ['external.json','download.log','after.log']]
assert len(list(Path('.').glob('*.pt')))==15 and len(list(Path('.').glob('*.safetensors')))==15
for tag in ['Results','Resume']:
 dest=Path('/mnt/workspace/A10-24'+tag+'.zip')
 tmp=dest.with_suffix('.part')
 with zipfile.ZipFile(tmp,'w',8,compresslevel=1) as z:
  hashes=[]
  for p in sorted(files):
   if (p.suffix=='.pt')!=(tag=='Resume'):continue
   data=p.read_bytes()
   hashes.append(hashlib.sha256(data).hexdigest()+'  '+p.name)
   z.writestr(p.name,data)
  z.writestr('sha256-'+tag+'.txt','\n'.join(hashes))
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(dest)
 print(dest,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
