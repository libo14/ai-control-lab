"""Extra CPU diagnostic: linear two-candidate distillation, no unembedding required."""
from pathlib import Path as P
import json,hashlib,numpy as np
r=P('../round30')
order=json.loads((r/'scan/order.json').read_bytes())
manifest=json.loads((r/'manifest.json').read_bytes())
X=[];a=[]
for j in range(0,2048,64):
 f=r/f'scan/b{j:04}.npz'
 assert hashlib.sha256(f.read_bytes()).hexdigest()==manifest['scan/'+f.name][1]
 b=np.load(f);assert np.array_equal(b['ix'],np.arange(j,j+64))
 v=b['x'];X.append((v.astype('uint32')<<16).view('float32') if v.dtype==np.uint16 else v)
 a.append(b['a'])
X=np.concatenate(X);a=np.concatenate(a).astype('d')
p=1/(1+np.exp(a[:,0]-a[:,1]))
def kl(x):
 return np.logaddexp(0,x)-p*x+np.log(p)*p+np.log1p(-p)*(1-p)
y=np.array([t['letter'] for t in json.loads((r/'bench.json').read_bytes())])
path=P('student');path.mkdir(exist_ok=True)
data=[]
for k,site in enumerate(order):
 f=path/f'k{k:02}.npz'
 if not f.exists():
  h=X[:,k].astype('d')
  u=h[:1536].mean(0);h-=u;h/=np.maximum(1e-8,np.linalg.norm(h,axis=1,keepdims=True))
  h=np.column_stack([h,np.ones(len(h))*.12])
  w=np.zeros(h.shape[1]);m=w.copy();v=w.copy()
  best=1e10
  for step in range(1,151):
   s=h[:1536]@w
   g=h[:1536].T@(1/(1+np.exp(-s))-p[:1536])/1536+1e-5*w
   m=.9*m+.1*g;v=.999*v+.001*g*g
   w-=.04*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
   if step%10==0:
    logits=h@w;val=kl(logits)[1536:1792].mean()
    if val<best:
     best=val
     np.savez(path/'tmp.npz',step=step,loss=val,mu=u,w=w,m=m,v=v,logits=logits)
     (path/'tmp.npz').replace(f)
 b=np.load(f);v=b['logits'];pred=v[-256:]>0
 data.append(dict(site=site,step=int(b['step']),val=float(b['loss']),test=float(kl(v)[-256:].mean()),agree=int(sum(pred==a[-256:].argmax(1))),correct=int(sum(pred==y[-256:]))))
 print(k,data[-1],flush=True)
P('student.json').write_text(json.dumps(data,indent=1))
