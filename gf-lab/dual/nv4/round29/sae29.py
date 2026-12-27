from pathlib import Path as P
import torch as t,numpy as np,time,os,json
from torch import nn
from safetensors.torch import save_file
D=P('/mnt/workspace/AMD28')
for tag in ['ink','q4']:
 fs=sorted((D/tag).glob('new*.npz'))
 assert np.array_equal(np.concatenate([np.load(f)['ix'] for f in fs]),np.arange(96,672))
 raw=t.tensor(np.concatenate([np.load(f)['x'][:,-1] for f in fs]),device='cuda')
 mu=raw[:384].mean(0);sd=(raw[:384]-mu).square().mean().sqrt()
 x=(raw-mu)/sd;dim=x.shape[1]
 for width in [512,1024]:
  name=f'{tag}_{width}'
  if P(name+'.npz').exists():continue
  t.manual_seed(29)
  enc=nn.Linear(dim,width).cuda();dec=nn.Linear(width,dim,bias=False).cuda()
  opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.001)
  def code(b):
   h=enc(b).relu();v,i=h.topk(8,dim=1)
   return t.zeros_like(h).scatter(1,i,v)
  for step in range(1,601):
   b=x[t.randint(384,(64,),device='cuda')]
   loss=(dec(code(b))-b).square().mean()
   opt.zero_grad();loss.backward();opt.step()
   if step%200==0:
    print(name,step,float(loss.detach()),time.ctime());assert t.isfinite(loss)
    t.save(dict(step=step,enc=enc.state_dict(),dec=dec.state_dict(),opt=opt.state_dict(),rng=t.cuda.get_rng_state()),name+'.part')
    P(name+'.part').replace(name+'.pt')
  with t.no_grad():
   h=code(x);recon=dec(h)
   fvu=(recon[480:]-x[480:]).square().sum()/x[480:].square().sum()
   rand=x@t.randn(dim,width,device='cuda')/dim**.5
   assert t.isfinite(h).all() and t.isfinite(fvu)
   save_file(dict(w=enc.weight,b=enc.bias,decoder=dec.weight,mu=mu,sd=sd),name+'.safetensors')
   np.savez_compressed(name+'.partial.npz',h=h.cpu().numpy(),random=rand.cpu().numpy(),fvu=float(fvu))
   P(name+'.partial.npz').replace(name+'.npz')
print('DONE')
