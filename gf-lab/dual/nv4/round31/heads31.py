# Attention head contributions through a single head ablation in the O projection input.
for layer in (15,16,17):
 att=net.layers[layer].self_attn
 dim=att.head_dim
 H=att.o_proj.linear.in_features//dim
 assert H*dim==att.o_proj.linear.in_features
 print('HEAD COUNT',layer,H,dim)
 for first in range(0,H,14):
  targets=list(range(first,min(first+14,H)))
  for pos in range(0,32,4):
   f=root/f'head{layer}_{first:02}_{pos:02}.npz'
   if f.exists():continue
   ix=np.array(plan['head_rows'][pos:pos+4]);n=len(ix);width=len(targets)+2
   acts=[]
   def capture(mod,args):
    h=args[0];sh=h.shape
    z=h.clone().reshape(n,width,-1,H,dim)
    base=z[:,0,-1].clone();acts.append(base)
    if len(acts)!=3:return
    z[:,1,-1]=base
    for q,u in enumerate(targets):z[:,q+2,-1,u]=0
    return (z.reshape(sh),)+args[1:]
   handle=att.o_proj.register_forward_pre_hook(capture)
   try:a=arr(forward(np.repeat(ix,width))).reshape(n,width,2)
   finally:handle.remove()
   assert len(acts)==3
   save(f,ix=ix,a=a,heads=np.array(targets),x=arr(t.stack(acts,1)))
   print('HEAD',layer,first,pos+4,'sham',abs(a[:,1]-a[:,0]).max(),time.ctime())
