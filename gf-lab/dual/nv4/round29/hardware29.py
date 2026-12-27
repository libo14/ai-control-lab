"""Reanalyse matched historical data, keeping the hardware and batch confounds explicit."""
import json,zipfile,numpy as np,io
from pathlib import Path as P
a=zipfile.ZipFile('../round27/Ink27Results.zip')
b=zipfile.ZipFile('../round28/AMD28-ink.zip')
assert json.loads(a.read('cases.json'))==json.loads(b.read('old28.json'))
def read(z,n):return np.load(io.BytesIO(z.read(n+'.npz')))
def cat(z,pat,key,step=8,axis=0):return np.concatenate([read(z,pat.format(i))[key] for i in range(0,96,step)],axis)
oldx=cat(a,'base{}','x');newx=cat(b,'ink/dyn{:04}','x')
olds=cat(a,'base{}','scores');news=cat(b,'ink/dyn{:04}','a')
ya=np.array([r['letter'] for r in json.loads(a.read('cases.json'))])
def pred(s):return s.argmax(-1)
def compare(u,v,x,y,truth):
 c=np.sum(x.astype(float)*y,axis=-1)/np.linalg.norm(x.astype(float),axis=-1)/np.linalg.norm(y.astype(float),axis=-1)
 mask=pred(u)!=pred(v);du=np.diff(u,axis=1)[:,0];dv=np.diff(v,axis=1)[:,0]
 return dict(n=len(mask),flips=int(mask.sum()),a10_correct=int(sum(pred(u)==truth)),amd_correct=int(sum(pred(v)==truth)),mad=float(np.mean(abs(du-dv))),cos=np.median(c,0).tolist(),gap_changed=float(np.median(abs(dv[mask]))) if mask.any() else None,gap_same=float(np.median(abs(dv[~mask]))))
result={'old':compare(olds,news,oldx,newx,ya)}
A=cat(a,'patch{}','scores',4).transpose(1,0,2)
B=cat(b,'ink/fix{:04}','a')
stable=cat(b,'ink/patch0_{:03}','stable')
valid=stable&(pred(A[0])==pred(B))&(pred(A[9])==pred(A[0]))&(pred(olds)==pred(B))
def impact(v,ref,ok,truth):
 p=pred(v);q=pred(ref)
 return [int(ok.sum()),int(sum(ok&(p!=q))),int(sum(ok&(q==truth)&(p!=truth))),int(sum(ok&(q!=truth)&(p==truth)))]
result['old_causal']={}
for j in range(3):
 z=cat(b,'ink/patch'+str(j)+'_{:03}','a',axis=1)
 for arm in [1,2]:
  ix=np.arange(96)^arm
  ok=valid&valid[ix]&(pred(z[0])==pred(B))
  result['old_causal'][f'loop{j+1}_{arm}']=impact(z[arm],B,ok,ya)
  if j==2:
   result['old_causal'][f'a10_loop3_{arm}']=impact(A[arm],A[0],ok,ya)
   result['old_causal'][f'different_{arm}']=int(sum(ok&(pred(A[arm])!=pred(z[arm]))))
if P('restore_ink/restore.json').exists():
 d=P('restore_ink')
 def collect(kind,k):return np.concatenate([np.load(d/f'{kind}{i:02}.npz')[k] for i in range(0,96,8)])
 acts=collect('base','x');scores=collect('base','a')
 def amd(k):return np.concatenate([read(b,f'ink/new{i:04}')[k] for i in range(576,672,8)])
 assert np.array_equal(collect('base','length'),amd('length'))
 truth=np.array([r['letter'] for r in json.loads(b.read('new28.json'))[-96:]])
 result['new']=compare(scores,amd('a'),acts,amd('x'),truth)
 result['batch_shift']=compare(collect('control','a'),scores,collect('control','x'),acts,truth)
 scores=collect('control','a')
 result['new_causal']={}
 for j in range(3):
  for arm in ('sham','relation','code'):
   result['new_causal'][arm+str(j)]=impact(collect('loop',arm+str(j)),scores,np.ones(96,bool),truth)
 for k,v in json.loads((d/'restore.json').read_text()).items():
  s=amd('a') if k=='previous' else collect('feedback',k)
  assert int(sum(pred(s)!=pred(scores)))==v['flips'] and int(sum(pred(s)==truth))==v['correct']
 result['restore']=json.loads((d/'restore.json').read_text())
print(result)
P('hardware29.json').write_text(json.dumps(result,indent=2))
