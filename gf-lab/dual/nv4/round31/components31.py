# Swap only attention or MLP outputs in each of three passes, one site per condition.
for layer in [15,16,17]:
 layer_obj=net.layers[layer]
 for pos in range(0,64,4):
  f=root/f'component{layer}_{pos:02}.npz'
  if f.exists():continue
  n=4;ix=np.array(plan['component_rows'][pos:pos+n]);width=14
  captured=[[],[]]
  def component(k):
   def apply(mod,args,out):
    h=out[0] if isinstance(out,tuple) else out
    shape=h.shape
    z=h.clone().reshape(n,width,-1,shape[-1])
    base=z[:,0,-1].clone();loop=len(captured[k]);captured[k].append(base)
    z[:,1,-1]=base
    for off in (1,2):z[:,1+6*k+2*loop+off,-1]=base[t.arange(n,device=h.device)^off]
    return (z.reshape(shape),)+out[1:] if isinstance(out,tuple) else z.reshape(shape)
   return apply
  handles=[v.register_forward_hook(component(k)) for k,v in enumerate([layer_obj.self_attn,layer_obj.mlp])]
  try:a=arr(forward(np.repeat(ix,width))).reshape(n,width,2)
  finally:
   for h in handles:h.remove()
  assert list(map(len,captured))==[3,3]
  save(f,ix=ix,a=a,x=arr(t.stack([t.stack(q,1) for q in captured],1)))
  print('COMP',layer,pos+4,'sham',abs(a[:,1]-a[:,0]).max(),time.ctime())
