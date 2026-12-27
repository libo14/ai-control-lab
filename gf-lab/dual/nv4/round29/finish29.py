from pathlib import Path as P
import json,time,zipfile,hashlib,subprocess as sp,sys,numpy as np,torch,os
from safetensors.torch import load_file
torch.set_num_threads(3)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(name,files):
 p=P('..')/('A10-029-'+name+'.zip')
 tmp=p.with_suffix('.partial')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for f in files:z.write(f)
 with zipfile.ZipFile(tmp) as z:
  assert z.testzip() is None
  for f in files:assert hashlib.sha256(z.read(str(f))).hexdigest()==sha(f)
 tmp.replace(p);print(name,p.stat().st_size,sha(p))
def verify(f):
 if f.suffix=='.pt':
  ck=torch.load(f,map_location='cpu',weights_only=True)
  assert ck['step']==(240 if f.name=='latest.pt' else 600) and ck['opt']['state']
  for group in ('enc','lora' if f.name=='latest.pt' else 'dec'):
   assert all(torch.isfinite(v).all() for v in ck[group].values())
 elif f.suffix=='.safetensors':
  assert all(torch.isfinite(v).all() for v in load_file(str(f)).values())
 elif f.suffix=='.npz':
  with np.load(f) as a:assert all(np.isfinite(a[k]).all() for k in a.files)
if __name__=='__main__':
 for i in range(360):
  if len(list(P('models').glob('*/done.json')))==8:break
  time.sleep(5)
 assert len(list(P('models').glob('*/done.json')))==8
 models=sorted(p for p in P('models').glob('*/*') if p.is_file())
 for f in models:verify(f)
 print('AV verified',len(models))
 pack('scores',[p for p in models if p.suffix in ('.json','.npz')]+list(P('.').glob('*.py')))
 with open('sae.log','a') as log:sp.run([sys.executable,'-u','sae29.py'],check=True,stdout=log,stderr=sp.STDOUT)
 files=sorted(f for f in P('.').glob('*') if f.suffix in ('.pt','.npz','.safetensors'))
 assert len(files)==12
 for f in files:verify(f)
 catalog={str(f):[f.stat().st_size,sha(f)] for f in models+files}
 P('files29.json').write_text(json.dumps(catalog,indent=2))
 pack('features',[p for p in files if p.suffix=='.npz']+[P('files29.json')])
 dest=P('../A10-029-full.zip')
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for f in models+files+list(P('.').glob('*.py'))+[P('files29.json'),P('new28.json')]:z.write(f)
 with zipfile.ZipFile(dest) as z:
  for k,v in catalog.items():assert hashlib.sha256(z.read(k)).hexdigest()==v[1]
 print('verified',dest.stat().st_size,sha(dest))
 print('DONE')
