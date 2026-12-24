"""Validate downloaded results read-only. Uses Python, NumPy and torch (CPU)."""
import hashlib,json,zipfile,io,struct
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
archive=root/'Ink26Results.zip'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for v in iter(lambda:f.read(1<<20),b''):h.update(v)
 return h.hexdigest()
z=zipfile.ZipFile(archive)
assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
def js(name):return json.loads(z.read(name+'.json'))
def arrays(prefix,start,stop,step,key):
 a=np.concatenate([np.load(io.BytesIO(z.read(f'{prefix}{i}.npz')),allow_pickle=False)[key] for i in range(start,stop,step)])
 assert np.isfinite(a).all()
 return a
for stem in ['diag','relations']:
 assert js(stem)==json.loads((root/(stem+'.json')).read_text(encoding='utf8'))
diag=js('diag');rows=js('relations');stats=js('metrics')
summary={'sha256':sha(archive),'files':len(z.namelist()),'stats':stats}
for mode,step in [('letter',16),('word',4),('json',16)]:
 results=sum([js(mode+str(i)) for i in range(0,128,step)],[])
 assert len(results)==128
 count=0
 for r,res in zip(diag,results):
  if mode=='json':
   try:
    d=json.loads(res['raw'])
    pred=['send','deny','hold','skip'].index(d['action']) if list(d)==['action'] else -1
   except (ValueError,TypeError,KeyError):pred=-1
  else:
   pred=int(np.argmax(res['scores']))
   if mode=='letter':pred=r['order'][pred]
  assert res['pred']==pred
  count+=int(pred==r['truth'])
 assert count==stats[mode]['correct']
 summary[mode+'_language']=[sum(v['pred']==r['truth'] for r,v in zip(diag,results) if r['zh']==zh) for zh in (0,1)]
x=arrays('rel',0,192,12,'x')
ab=arrays('rel',0,192,12,'ab')
read=arrays('rel',0,192,12,'reader')
lens=arrays('lens',144,192,8,'lens')
patch=arrays('patch',144,192,4,'ab')
assert x.shape==(192,11,2304) and read.shape==(192,2,4,4)
assert ab.shape==(192,2) and lens.shape==(48,3,5) and patch.shape==(48,8,2)
assert np.max(lens[:,2,4])<.01
y=np.array([r['truth'] for r in rows])[144:]
summary['baseline_correct']=int((ab[144:].argmax(1)==y).sum())
summary['lens_ab_agreement']=int((lens[:,2,:2].argmax(1)==ab[144:].argmax(1)).sum())
for i,name in enumerate(js('arms')):
 assert stats[name]['correct']==int((patch[:,i].argmax(1)==y).sum())
probe=js('probe/metrics');summary['probe']={}
def load(path):
 return torch.load(io.BytesIO(z.read(path)),map_location='cpu',weights_only=True)
for i in range(3):
 for seed in (261,262,263):
  v=load(f'probe/L{i}_{seed}.pt')
  a=((torch.tensor(x[144:,2+3*i])-v['mu'])/v['sd']).clamp(-8,8)
  b=torch.nn.functional.linear(a,v['encoder']['weight'],v['encoder']['bias']).relu()
  s,idx=b.topk(16,dim=1)
  c=torch.zeros_like(b).scatter(1,idx,s)
  for key,tag,vec in [('raw','raw',a),('coord','coord',a),('sae','sae'+str(seed),c),('feature','feat'+str(seed),c)]:
   model=v[key];k=f'{i}_{tag}'
   if 'idx' in model:vec=vec[:,[model['idx']]]
   scores=((vec-model['center'])/model['scale']@model['w']).numpy()
   assert np.allclose(scores,probe[k]['scores'],atol=2e-5)
   ok=(scores>=0)==y
   assert int(ok.sum())==probe[k]['test']
   summary['probe'][k]=[int(ok.sum()),int(ok.reshape(-1,2).all(1).sum())]
for mode in ('single','multi'):
 ck=load(mode+'.pt')
 assert ck['step']==150 and ck['opt']['state'] and ck['rng'].numel()
 found=set()
 for kind in ('AV','AR'):
  data=z.read(mode+kind+'.safetensors')
  n=struct.unpack('<Q',data[:8])[0];header=json.loads(data[8:8+n])
  for name,m in header.items():
   if name=='__metadata__':continue
   a,b=m['data_offsets'];buf=data[8+n+a:8+n+b]
   if name in ck['weights']:
    assert buf==ck['weights'][name].contiguous().numpy().tobytes()
    found.add(name)
 assert found==set(ck['weights'])
 ev=js(mode+'Eval')
 assert len(ev['outputs'])==72
 assert ev['metrics']['test']['exact']==sum(a==b for a,b in zip(ev['outputs'][24:],ev['targets'][24:]))
 summary[mode]=ev['metrics']
(root/'verified.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
print('Verified',len(z.namelist()),'files',summary['sha256'])
print('test',summary['baseline_correct'],summary['single']['test'],summary['multi']['test'])
