import torch as t,numpy as np,json,sys
from torch import nn
from safetensors.torch import save_file
t.manual_seed(1729);tag=sys.argv[1];x=t.tensor(np.load('/tmp/'+tag+'.npy')[::2,-1],device='cuda');mu=x[:120].mean(0);scale=(x[:120]-mu).square().mean().sqrt();x=(x-mu)/scale;d=x.size(1);n=d*2;k=32
enc=nn.Linear(d,n,device='cuda');dec=nn.Linear(n,d,bias=False,device='cuda');dec.weight.data.copy_(nn.functional.normalize(enc.weight).T);opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.0008)
def f(a):
 b=enc(a).relu();v,i=b.topk(k);z=t.zeros_like(b).scatter_(1,i,v);return dec(z),z
best=1e9
for step in range(501):
 a=x[t.randint(120,(64,))];y,z=f(a);loss=(y-a).square().mean();opt.zero_grad();loss.backward();opt.step();dec.weight.data.copy_(nn.functional.normalize(dec.weight.data,dim=0))
 if step%50==0:
  with t.no_grad():
   val=float((f(x[120:160])[0]-x[120:160]).square().mean());print(step,float(loss.detach()),val)
   if val<best:best=val;params=[p.detach().clone() for p in (enc.weight,enc.bias,dec.weight)]
with t.no_grad():
 enc.weight.copy_(params[0]);enc.bias.copy_(params[1]);dec.weight.copy_(params[2]);y,z=f(x);e=x[160:];r=dict(width=n,k=k,dead=int((z[:120].sum(0)==0).sum()),test_fvu=float((y[160:]-e).square().sum()/e.square().sum()),l0=float((z[160:]>0).sum(1).float().mean()));print(r);json.dump(r,open(tag+'_sae.json','w'));np.save('/tmp/'+tag+'_z.npy',z.cpu().numpy());save_file(dict(W=params[0],b=params[1],D=params[2],mean=mu,scale=scale),tag+'_sae.safetensors')
