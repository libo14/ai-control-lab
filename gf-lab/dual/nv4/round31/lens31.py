# Decode fixed A/B readout at every actual execution point, preserving RMSNorm and model head.
import gc
order=plan['order']
batches=[np.load(prev/f'scan/b{i:04}.npz') for i in range(0,2048,64)]
assert np.array_equal(np.concatenate([b['ix'] for b in batches]),np.arange(2048))
scores=t.tensor(np.concatenate([b['a'] for b in batches]),device='cuda')
Q=scores.softmax(-1)
W=m.lm_head.weight[ids].detach()
assert W.shape==(2,2304)
net.norm.requires_grad_(False)
def decode(x):
 y=net.norm(x).to(W.dtype)
 return m.logit_softcap(t.nn.functional.linear(y,W).float())
for route in sorted(root.glob('route*.npz')):
 with np.load(route) as d:
  output=decode(t.tensor(d['final'],device='cuda'))
  save(root/('verify'+route.name),ix=d['ix'],logits=arr(output),ref=d['a'])
def kl(logits):
 return (Q*(Q.log()-logits.log_softmax(-1))).sum(-1)
X=np.concatenate([b['x'] for b in batches])
def fetch(k):
 a=X[:,k].copy()
 if a.dtype==np.uint16:a=(a.astype('uint32')<<16).view('float32')
 return t.from_numpy(a).cuda()
for k in range(len(order)):
 f=root/f'raw{k:02}.npz'
 if not f.exists():
  y=decode(fetch(k))
  save(f,logits=arr(y),kl=arr(kl(y)),ref=arr(scores))
  if k==len(order)-1:print('FINAL LENS',arr((y-scores).abs().max()),arr((y.argmax(1)!=scores.argmax(1)).float().sum()))
print('RAW DONE')
# A constrained Tuned Lens for two output tokens. A rank-1 input-dependent residual in the unembedding contrast direction before final norm.
u=t.nn.functional.normalize((W[1]-W[0]).float(),dim=0)
for k in range(len(order)):
 f=root/f'tuned{k:02}.npz'
 if f.exists():continue
 x=fetch(k);mu=x[:1536].mean(0);sd=x[:1536].std(0).clamp(min=1e-4)
 h=((x-mu)/sd).clamp(-8,8)
 scale=x[:1536].square().mean().sqrt()
 with t.enable_grad():
  w=t.zeros(x.shape[1],device=x.device,requires_grad=True);bias=t.zeros((),device=x.device,requires_grad=True)
  opt=t.optim.AdamW([w,bias],lr=.003)
  best=1e12
  for step in range(121):
   z=x+scale*(h@w+bias)[:,None]*u
   logits=decode(z)
   losses=kl(logits)
   if step%10==0:
    val=losses[1536:1792].mean().item()
    if val<best:
     best=val
     state=dict(step=step,mu=mu,sd=sd,scale=scale,w=w.detach().clone(),bias=bias.detach().clone(),u=u,optimizer=opt.state_dict())
     t.save(state,root/'tmp.pt');(root/'tmp.pt').replace(root/f'lens{k:02}.pt')
     output=dict(step=np.array(step),logits=arr(logits),kl=arr(losses),w=arr(w).copy(),bias=arr(bias),scale=arr(scale),mu=arr(mu),sd=arr(sd),u=arr(u))
   if step==120:break
   opt.zero_grad();losses[:1536].mean().backward();opt.step()
 save(f,**output)
 print('TUNED',k,best)
