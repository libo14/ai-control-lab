"""Verify the GPU archive and evaluate transfer with no round 27 training."""
from pathlib import Path
import zipfile, numpy as np, json, hashlib, re, io
from collections import Counter
root=Path(__file__).resolve().parent
assert Path.cwd()==root
blob=Path('Ink27Results.zip')
sha=hashlib.sha256(blob.read_bytes()).hexdigest()
if Path('cloud.sha256').exists():assert sha==Path('cloud.sha256').read_text().split()[0]
print('SHA256',sha)
z=zipfile.ZipFile(blob)
assert z.testzip() is None
def read(n):return json.loads(z.read(n+'.json'))
def stack(name,step,n,key):
 v=np.concatenate([np.load(io.BytesIO(z.read(name+str(i)+'.npz')),allow_pickle=False)[key] for i in range(0,n,step)])
 assert np.isfinite(v).all()
 return v
def clean(s):return s.decode('utf-8-sig').replace('\r\n','\n').strip()
assert clean(z.read('Ink27.py'))==clean(Path('Ink27.py').read_bytes())
arms=read('arms');rows=read('cases')
assert rows==json.loads(Path('cases.json').read_bytes())
assert arms==json.loads(Path('arms.json').read_bytes())
assert len(set(z.namelist()))==len(z.namelist())==49
for i,r in enumerate(rows):
 assert r['g']==i//4 and r['reverse']==(i//2)%2
 user,node=re.search(r'May (U\d+) read (P\d+)',r['q']).groups()
 links=dict(e.split('->') for e in r['q'].split('Edges: ')[1].strip().strip('.').split(', '))
 for j in range(r['depth']):node=links[node]
 assert int(node!=user)==r['y'] and (r['y']^r['reverse'])==r['letter']
 assert Counter(r['ab'])==Counter(rows[i//4*4]['ab'])
def decode(raw):
 try:
  obj=json.loads(raw)
  if list(obj)==['action']:return ['allow','deny'].index(obj['action'])
 except (KeyError,ValueError,TypeError):pass
 return -1
generated=sum([read(f'json{i}') for i in range(0,48,12)],[])
assert len(generated)==48 and all(decode(o['raw'])==o['pred'] for o in generated)
a=stack('base',8,96,'scores')
x=stack('base',8,96,'x')
b=stack('patch',4,96,'scores')
v=stack('patch',4,96,'x')
w=stack('word',8,48,'scores')
assert a.shape==(96,2) and b.shape==(96,11,2) and x.shape==(96,3,2304) and v.shape==(96,2304) and w.shape==(48,2)
y=np.array([r['y'] for r in rows])
gold=np.array([r['letter'] for r in rows])
depth=np.array([r['depth'] for r in rows])
mask=np.arange(96)%4<2
pred=a.argmax(1);pm=b.argmax(2);base=pm[:,0]
eligible=(base==gold).reshape(-1,4).all(1).repeat(4)
stable=(base==pred).reshape(-1,4).all(1).repeat(4)
robust=eligible&stable
metrics=dict(archive=sha,members=len(z.namelist()),baseline_agree=int((base==pred).sum()),sham_flips=int((pm[:,9]!=base).sum()),eligible_groups=int(eligible.sum()/4),stable_eligible_groups=int(robust.sum()/4))
assert np.isfinite(b).all()
metrics['arms']={}
for j,k in enumerate(arms):
 f=pm[:,j]!=base
 metrics['arms'][k]=dict(flips=int(f.sum()),stable=int(f[robust].sum()),correct=int((pm[:,j]==gold).sum()),delta=float(np.mean(((b[:,j,0]-b[:,j,1])-(b[:,0,0]-b[:,0,1]))*(1-2*gold))))
metrics['format']={}
for tag,ans in [('normal',pred[mask]),('reverse',1-pred[~mask]),('word',w.argmax(1)),('json',np.array([o['pred'] for o in generated]))]:
 ok=ans==y[mask]
 metrics['format'][tag]=dict(correct=int(ok.sum()),pairs=int(ok.reshape(-1,2).all(1).sum()),by_depth=[int(ok[depth[mask]==d].sum()) for d in (1,2,3)],false_allow=int(((ans==0)&(y[mask]==1)).sum()),invalid=int((ans<0).sum()))
# Compare old error probe by loop on new data. No labels from round 27 in fit.
with zipfile.ZipFile('../round26/CheckInk26.zip') as old:
 raw=[np.load(io.BytesIO(old.read(f'rel{i}.npz'))) for i in range(0,192,12)]
 prev=np.concatenate([u['x'] for u in raw])
 actual=np.concatenate([u['ab'] for u in raw]).argmax(1)
 targets=np.array([r['truth'] for r in json.loads(old.read('relations.json'))])
err=(actual!=targets).astype(float)
metrics['loops']={}
weights={}
for j in range(3):
 h=prev[:,3+j*3].astype(float)
 mu=h.mean(0);sd=h.std(0,ddof=1).clip(1e-5)
 z0=((np.vstack([h,x[:,j]])-mu)/sd).clip(-8,8)
 center=z0[:192].mean(0);z0-=center
 norm=np.sqrt((z0[:192]**2).sum(1).mean());z0/=norm
 t=z0[:192]
 coef=t.T@np.linalg.solve(t@t.T+.1*np.eye(192),err-err.mean())
 s=z0[192:]@coef+err.mean()
 for k,vec in dict(mean=mu,std=sd,center=center,norm=norm,coef=coef,bias=err.mean(),score=s).items():weights[f'L{j+1}_{k}']=vec
 out={}
 for k,m in [('ordinary',mask),('reversed',~mask)]:
  bad=pred[m]!=gold[m]
  order=np.argsort(-s[m],kind='stable')
  out[k]=[int(bad[order[:n]].sum()) for n in [5,10]]
 metrics['loops'][j+1]=out
np.savez('frozen27.npz',**weights)
f=np.load('frozen27.npz')
for j in range(3):
 k=f'L{j+1}_'
 q=((x[:,j]-f[k+'mean'])/f[k+'std']).clip(-8,8)-f[k+'center']
 assert np.allclose(q/f[k+'norm']@f[k+'coef']+f[k+'bias'],f[k+'score'])
summary=json.loads(Path('results27.json').read_bytes())
for k in ('ordinary','reversed'):assert metrics['loops'][3][k]==summary[k]['direct']
for k in metrics['format']:
 for field in ['correct','invalid','false_allow']:assert metrics['format'][k][field]==summary[k][field]
Path('verified27.json').write_text(json.dumps(metrics,indent=2))
print('VERIFIED',metrics)

