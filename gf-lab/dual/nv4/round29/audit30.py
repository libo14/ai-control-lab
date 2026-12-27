from pathlib import Path as P
import zipfile,hashlib,numpy as np,io,json,sys,shutil
def sha(x):return hashlib.sha256(x).hexdigest()
p=P('A10-029-ink.zip')
if not p.exists():
 src=P.home()/'Downloads'/p.name
 assert sha(src.read_bytes())==sys.argv[1]
 shutil.copyfile(src,p)
assert sha(p.read_bytes())==sys.argv[1]
with zipfile.ZipFile(p) as z:
 hashes=json.loads(z.read('checksums.json'))
 assert set(z.namelist())==set(hashes)|{'checksums.json'}
 for k,h in hashes.items():
  assert sha(z.read(k))==h
  if k.startswith('restore_ink/'):
   assert (P(k).resolve().parent==P('restore_ink').resolve())
   z.extract(k)
 assert z.read('runink.py')==P('runink.py').read_bytes()
 assert json.loads(z.read('new28.json'))==json.loads(P('../round28/new28.json').read_bytes())
 for f in ['environment.json','runink.log','checksums.json']:z.extract(f)
 print('verified',len(hashes),sha(p.read_bytes()))
root=P('restore_ink')
spec=json.loads((root/'spec.json').read_bytes())
assert spec['script']==sha(P('runink.py').read_bytes())
with zipfile.ZipFile('../round28/AMD28-ink.zip') as z:
 original=json.loads(z.read('ink/spec.json'))
 assert all(original[k]==spec[k] for k in ['hf','mx','samples','config','ids'])
def read(key,field):
 return np.concatenate([np.load(root/f'{key}{i:02}.npz')[field] for i in range(0,96,8)])
assert np.array_equal(read('base','ix'),np.arange(576,672))
assert np.array_equal(read('control','ix'),np.arange(96))
for k in ['base','control']:
 x=read(k,'x')
 assert x.shape==(96,3,2304) and np.isfinite(x).all()
b=read('feedback','baseline')
assert np.array_equal(read('control','a'),b)
truth=np.array([r['letter'] for r in json.loads(P('../round28/new28.json').read_bytes())[-96:]])
def logp(x):
 x=x.astype(float)
 return x-np.logaddexp(x[:,:1],x[:,1:])
def pred(x):return x.argmax(-1)
log=logp(b)
checks={}
for key,row in json.loads((root/'restore.json').read_text()).items():
 if key=='previous':continue
 a=read('feedback',key)
 kl=(np.exp(log)*(log-logp(a))).sum(-1).mean()
 assert row['correct']==sum(pred(a)==truth) and row['flips']==sum(pred(a)!=pred(b))
 assert abs(row['kl']-kl)<1e-9
 checks[key]=float(abs(a-b).max())
ctrl={}
for j in range(3):
 for k in ['sham','relation','code']:
  a=read('loop',k+str(j))
  assert a.shape==(96,2) and np.isfinite(a).all()
  ctrl[k+str(j)]=dict(flips=int(sum(pred(a)!=pred(b))),max_delta=float(abs(a-b).max()))
summary={'sha256':sha(p.read_bytes()),'files':len(hashes),'condition_deltas':checks,'loop':ctrl,'batch_sizes':read('control','size').tolist()}
for m in ['last','multi']:
 summary[m+'_agreement']=int(sum(pred(read('feedback',m+'_generated'))==pred(read('feedback',m+'_center'))))
P('audit30.json').write_text(json.dumps(summary,indent=2))
print(summary)
