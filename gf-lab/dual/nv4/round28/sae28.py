import torch as t,numpy as np,sys,json
from pathlib import Path as P
root=P(sys.argv[1])
X=t.tensor(np.concatenate([np.load(f)['x'] for f in sorted(root.glob('new*.npz'))]),device='cuda')
assert len(X)==576
from torch import nn
from safetensors.torch import save_file
stats=[]
for j in range(X.size(1)):
 t.manual_seed(28+j)
 x=X[:,j];mu=x[:384].mean(0);sd=(x[:384]-mu).square().mean().sqrt()
 x=(x-mu)/sd
 d=x.size(1);enc=nn.Linear(d,128).cuda();dec=nn.Linear(128,d,bias=False).cuda()
 opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.001)
 def code(b):
  r=enc(b).relu();v,i=r.topk(8,1)
  return t.zeros_like(r).scatter(1,i,v)
 for k in range(400):
  batch=x[t.randint(384,(64,),device='cuda')]
  h=code(batch);loss=(dec(h)-batch).square().mean()
  opt.zero_grad();loss.backward();opt.step()
 with t.no_grad():
  h=code(x);z=dec(h)
  r=dict(fvu=float((z[480:]-x[480:]).square().sum()/x[480:].square().sum()),alive=int((h[:384].sum(0)>0).sum()),l0=float((h[480:]>0).float().sum(1).mean()))
  assert t.isfinite(h).all()
  save_file(dict(w=enc.weight,b=enc.bias,decoder=dec.weight,mu=mu,sd=sd),root/f'sae{j}.safetensors')
  np.savez(root/f'features{j}.npz',h=h.cpu().numpy(),random=(x@t.randn(d,128,device='cuda')/d**.5).cpu().numpy())
  stats.append(r);print(j,r)
json.dump(stats,open(root/'sae.json','w'))
