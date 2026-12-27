from pathlib import Path as P
import torch as t,numpy as np,time,os,json
from torch import nn
from safetensors.torch import save_file
from data30 import init,site
order,_,_=init()
for tag in ['ink']:
 raw=t.tensor(site(order.index([17,3])),device='cuda')
 mu=raw[:1536].mean(0);sd=(raw[:1536]-mu).square().mean().sqrt()
 x=(raw-mu)/sd;dim=x.shape[1]
 for width in [4096,8192]:
  name=f'{tag}_{width}'
  if P(name+'.npz').exists():continue
  t.manual_seed(29)
  enc=nn.Linear(dim,width).cuda();dec=nn.Linear(width,dim,bias=False).cuda()
  opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.001)
  def code(b):
   h=enc(b).relu();v,i=h.topk(8,dim=1)
   return t.zeros_like(h).scatter(1,i,v)
  start=1
  if P(name+'.pt').exists():
   ck=t.load(name+'.pt',weights_only=True)
   enc.load_state_dict(ck['enc']);dec.load_state_dict(ck['dec']);opt.load_state_dict(ck['opt']);t.cuda.set_rng_state(ck['rng']);start=ck['step']+1
  for step in range(start,1201):
   b=x[t.randint(1536,(64,),device='cuda')]
   loss=(dec(code(b))-b).square().mean()
   opt.zero_grad();loss.backward();opt.step()
   if step%200==0:
    print(name,step,float(loss.detach()),time.ctime());assert t.isfinite(loss)
    t.save(dict(step=step,enc=enc.state_dict(),dec=dec.state_dict(),opt=opt.state_dict(),rng=t.cuda.get_rng_state()),name+'.part')
    P(name+'.part').replace(name+'.pt')
  with t.no_grad():
   h=code(x);recon=dec(h)
   fvu=(recon[1792:]-x[1792:]).square().sum()/x[1792:].square().sum()
   rand=h[:1536].gt(0).sum(0)
   assert t.isfinite(h).all() and t.isfinite(fvu)
   save_file(dict(w=enc.weight,b=enc.bias,decoder=dec.weight,mu=mu,sd=sd),name+'.safetensors')
   np.savez_compressed(name+'.partial.npz',h=h.cpu().numpy(),train_use=rand.cpu().numpy(),fvu=float(fvu))
   P(name+'.partial.npz').replace(name+'.npz')
print('DONE')
