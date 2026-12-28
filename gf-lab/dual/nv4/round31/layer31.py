import gc
def evaluate(ix,targets):
 n=len(ix);width=2+2*len(targets)
 called={};base={}
 def hook(k):
  def patch(mod,args,out):
   called[k]=called.get(k,0)+1
   key=[k,called[k]]
   if key not in targets:return
   j=targets.index(key)
   h=out[0] if isinstance(out,tuple) else out
   v=h[:,-1].reshape(n,width,-1).clone()
   before=v[:,0].clone();base[j]=before
   v[:,1]=before
   for off in [1,2]:
    v[:,1+2*j+off]=before[t.arange(n,device=h.device)^off]
   z=h.clone();z[:,-1]=v.flatten(0,1)
   return (z,)+out[1:] if isinstance(out,tuple) else z
  return patch
 hooks=[net.layers[k].register_forward_hook(hook(k)) for k in sorted(set(u for u,v in targets))]
 try:a=arr(forward(np.repeat(ix,width))).reshape(n,width,2)
 finally:
  for h in hooks:h.remove()
 assert len(base)==len(targets)
 return a,arr(t.stack([base[i] for i in range(len(targets))],1))
for g in range(3):
 targets=plan['targets'][7*g:7*g+7]
 for start in range(0,64,4):
  f=root/f'layer{g}_{start:02}.npz'
  if f.exists():continue
  ix=np.array(plan['layer_rows'][start:start+4])
  try:a,x=evaluate(ix,targets)
  except t.cuda.OutOfMemoryError:
   print('reduce',g,start);a=None
  if a is None:
   gc.collect();t.cuda.empty_cache()
   parts=[evaluate(ix,part) for part in [targets[:4],targets[4:]]]
   for j,(a,x) in enumerate(parts):save(root/f'partial_layer{g}_{start:02}_{j}.npz',ix=ix,a=a,x=x)
   assert np.array_equal(parts[0][0][:,:2],parts[1][0][:,:2])
   a=np.concatenate([parts[0][0],parts[1][0][:,2:]],1)
   x=np.concatenate([p[1] for p in parts],1)
  save(f,ix=ix,a=a,x=x,targets=np.array(targets))
  print('LAYERS',g,start+4,'sham',abs(a[:,1]-a[:,0]).max(),time.ctime())
