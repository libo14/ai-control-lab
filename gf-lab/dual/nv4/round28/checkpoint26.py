from pathlib import Path as P
import time,json,zipfile,hashlib,numpy as np,torch,os,sys
from safetensors.torch import load_file
os.chdir(P(__file__).resolve().parent)
R=P('..')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ready(f):
 for i in range(1320):
  if f.exists():return
  time.sleep(5)
 raise TimeoutError(f)
def verify(tag):
 root=P(tag)
 path=R/f'AMD28-{tag}.zip'
 ready(path)
 info={'files':{},'checkpoints':{}}
 with zipfile.ZipFile(path) as z:
  m=json.loads(z.read('sha256.json'))
  for n,h in m.items():
   assert hashlib.sha256(z.read(n)).hexdigest()==h,n
   if n.startswith(tag+'/'):assert digest(P(n))==h,n
  info['members']=len(m)
 info['sha256']=digest(path)
 for mode in ['last','multi']:
  ck=torch.load(root/f'av{mode}.pt',map_location='cpu',weights_only=True)
  assert ck['step']==240 and ck['opt']['state'] and ck['rng'].numel()>0
  for group in ['lora','enc']:
   assert ck[group] and all(torch.isfinite(v).all() for v in ck[group].values())
  info['checkpoints'][mode]=int(ck['step'])
 for f in sorted(root.glob('*.safetensors')):
  weights=load_file(str(f))
  assert all(torch.isfinite(v).all() for v in weights.values())
  info['files'][f.name]=sum(v.numel() for v in weights.values())
 assert len(info['files'])==(7 if tag=='ink' else 8)
 def batches(d,kind,start,end):
  files=sorted(d.glob(kind+'[0-9]*.npz'))
  ix=[]; shapes=set()
  for f in files:
   with np.load(f) as v:
    assert all(np.isfinite(v[k]).all() for k in v.files)
    ix.extend(v['ix'].tolist());shapes.add(v['x'].shape[1:])
  assert sorted(ix)==list(range(start,end)) and len(shapes)==1
  return [len(ix),*next(iter(shapes))]
 info['new']=batches(root,'new',96,672)
 for k in ['fix','dyn','order','one','rep','single']:batches(root,k,0,96)
 print(tag,info,flush=True)
 if tag=='q4':
  with open(path,'rb') as fp:
   i=0
   while block:=fp.read(30*2**20):
    dst=R/f'Backup28-q4-{i}.part'
    tmp=dst.with_suffix('.writing')
    tmp.write_bytes(block);tmp.replace(dst);i+=1
  info['parts']=i
 P(f'checked_{tag}.json').write_text(json.dumps(info,indent=1))
 return info
if __name__=='__main__':
 torch.set_num_threads(3)
 results={tag:verify(tag) for tag in sys.argv[1:]}
 if 'q4' in results:
  ready(R/'Replay28.zip')
  with zipfile.ZipFile(R/'Replay28.zip') as z:assert z.testzip() is None
  for tag in ['q4','ink','q2']:
   extra=P('extra_'+tag);restore=P('restore_'+tag)
   assert (extra/'out.json').exists() and (restore/'restore.json').exists()
   assert len(list(restore.glob('feedback*.npz')))==12
   for f in list(extra.glob('*.npz'))+list(restore.glob('*.npz')):
    with np.load(f) as data:assert all(np.isfinite(data[k]).all() for k in data.files)
   with zipfile.ZipFile(R/f'Extra28-{tag}.zip') as z:
    assert z.testzip() is None
    for f in extra.glob('*.npz'):assert z.read(str(f))==f.read_bytes()
  files=sorted([f for f in R.glob('*.zip') if f.name.startswith(('AMD28-','Evidence28-','Extra28-','Replay28.'))]+list(R.glob('Vectors28-*.npz')))
  meta={f.name:[f.stat().st_size,digest(f)] for f in files}
  meta['verified']=results
  (R/'Backup28-q4-index.json').write_text(json.dumps(meta,indent=2))
  print('VERIFIED',len(files),digest(R/'Backup28-q4-index.json'),flush=True)
