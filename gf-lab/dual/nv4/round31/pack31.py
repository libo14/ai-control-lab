from pathlib import Path as P
import json,zipfile,hashlib
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
r=P('results')
for prefix,count in [('layer',48),('component',48),('route',8),('verify',8),('raw',48),('tuned',48),('lens',48)]:
 assert len(list(r.glob(prefix+'*.'+('pt' if prefix=='lens' else 'npz'))))==count,prefix
assert len(list(r.glob('head*.npz')))>=24
files=sorted([*P('.').glob('*.py'),P('bench.json'),*r.glob('*.npz'),*r.glob('*.pt'),*r.glob('*.json')])
manifest={str(f):[f.stat().st_size,digest(f)] for f in files}
path=P('../A10-R31.zip')
with zipfile.ZipFile(path,'w',8,compresslevel=4) as z:
 for f in files:z.write(f)
 z.writestr('manifest.json',json.dumps(manifest,indent=1))
with zipfile.ZipFile(path) as z:assert z.testzip() is None
print('R31 archive',len(files),path.stat().st_size,digest(path))
if path.stat().st_size>30*1024**2:
 with path.open('rb') as f:
  k=0
  while data:=f.read(30*1024**2):
   part=P(f'../A10-R31-{k:02}.part')
   part.write_bytes(data);k+=1
   print('R31 part',part,part.stat().st_size,digest(part))
