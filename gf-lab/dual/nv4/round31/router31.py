# Distinct expert ids at the final input token. Hook the expert pool rather than treating soft logits as actual route decisions.
targets={}
for j,layer in enumerate(net.layers):
 for nm,mod in layer.named_modules():
  if nm.endswith('experts') and hasattr(mod,'gate_up_proj'):
   targets[j]=mod
print('EXPERT MODULES',list(targets))
assert targets
for pos in range(0,256,32):
 f=root/f'route{pos:03}.npz'
 if f.exists():continue
 ix=np.array(plan['route_rows'][pos:pos+32]);n=len(ix)
 parts=[];sites=[];weights=[]
 def route(k):
  def capture(mod,args,kwargs):
   vals=[u for u in (*args,*kwargs.values()) if t.is_tensor(u)]
   integers=[x for x in vals if x.dtype in [t.int32,t.int64] and x.numel()%(n*mx)==0]
   assert len(integers)==1,[(v.dtype,v.shape) for v in vals]
   a=integers[0];v=next(v for v in vals if v.shape==a.shape and v.is_floating_point())
   parts.append(a.reshape(n,mx,-1)[:,-1].clone())
   weights.append(v.reshape(n,mx,-1)[:,-1].clone())
   sites.append(k)
  return capture
 handles=[v.register_forward_pre_hook(route(k),with_kwargs=True) for k,v in targets.items()]
 final=[];handles.append(net.norm.register_forward_pre_hook(lambda m,args:final.append(args[0][:,-1].clone())))
 try:a=arr(forward(ix))
 finally:
  for h in handles:h.remove()
 assert len(parts)>0
 save(f,ix=ix,a=a,sites=np.array(sites),final=arr(final[-1]),experts=t.stack(parts,1).int().cpu().numpy(),weight=arr(t.stack(weights,1)))
 print('ROUTE',pos+32,len(parts),time.ctime())
