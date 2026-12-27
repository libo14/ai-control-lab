import torch as t,numpy as np,sys,json
from pathlib import Path as P
from torch import nn
from safetensors.torch import save_file
g=P('../gf-amd-1216/stage17')
stats={}
for name in ('mini','q4'):
 root=P('history')/name;root.mkdir(parents=True,exist_ok=True)
 a=json.load(open(g/(name+'_pairs.json')))
 X=t.tensor(np.load(g/(name+'_hint.npy')),device='cuda').float()
 y=t.tensor([r['truth']!=r['h'] for r in a],device='cuda').float()
 assert len(X)==len(y)==876
 mu=X[:600].mean(0);sd=(X[:600]-mu).square().mean().sqrt()
 x=(X-mu)/sd;d=x.shape[1]
 def test(v):
  b=nn.functional.normalize(v-v[:600].mean(0));c=y[:600].mean()
  w=b[:600].T@t.linalg.solve(b[:600]@b[:600].T+t.eye(600,device='cuda'),y[:600]-c)
  s=b[600:]@w+c
  return int(y[600:][s.argsort(descending=True,stable=True)[:58]].sum()),w,s
 for k in [28,29,30]:
  t.manual_seed(k)
  enc=nn.Linear(d,512).cuda();dec=nn.Linear(512,d,bias=False).cuda()
  opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.0008)
  def code(b):
   r=enc(b).relu();v,i=r.topk(16,1)
   return t.zeros_like(r).scatter(1,i,v)
  for j in range(500):
   z=x[t.randint(600,(64,),device='cuda')]
   loss=(dec(code(z))-z).square().mean()
   opt.zero_grad();loss.backward();opt.step()
  with t.no_grad():
   h=code(x);random=t.randn(d,512,device='cuda')/d**.5
   hits,w,s=test(h);rh,rw,rs=test(x@random)
   result=dict(hits=hits,random=rh,raw=test(x)[0],fvu=float((dec(h[600:])-x[600:]).square().sum()/x[600:].square().sum()))
   assert t.isfinite(h).all()
   save_file(dict(enc=enc.weight,bias=enc.bias,dec=dec.weight,mu=mu,sd=sd,center=h[:600].mean(0),coef=w,random=random,rcoef=rw),root/f'{k}.safetensors')
   np.savez(root/f'{k}.npz',codes=h.cpu().numpy(),scores=s.cpu().numpy(),ctrl=rs.cpu().numpy())
   stats[name+str(k)]=result;print(name,k,result)
   json.dump(stats,open('historic_sae.json','w'),indent=1)
