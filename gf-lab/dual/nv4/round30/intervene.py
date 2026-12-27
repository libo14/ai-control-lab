from safetensors.torch import load_file
import gc
mode=sys.argv[1]
assert mode in ['patch','feedback']
sel=json.load(open('sites.json'))
sites=[sel['order'][sel['best']],[17,3]] if mode=='patch' else [[17,3]]
names=['base']
if mode=='patch':
 for k in range(2):names+=[f'{key}{k}' for key in ['identity','relation','code']]
else:
 names+=['identity','generated','half','depth','shuffle','mean']
 ar=load_file('nla/ar.safetensors')
 pool=ar['mean']+ar['recon']*ar['sd']
 probs=np.load('nla/score240.npz')['probs'][-256:]
 guess=t.tensor(probs.argmax(1))
 sources={'generated':pool[guess],'half':pool[guess^1],'depth':pool[guess^2],'shuffle':pool[guess.roll(4)],'mean':ar['mean'].expand(256,-1)}
dump(mode,dict(sites=sites,arms=names))
def experiment(start,n):
 seen={};before=[]
 def hook(layer):
  def apply(mod,args,out):
   seen[layer]=seen.get(layer,0)+1
   here=[layer,seen[layer]]
   if here not in sites:return
   h=out[0] if isinstance(out,tuple) else out
   z=h.clone();last=z[:,-1].reshape(n,len(names),-1).clone();ref=last[:,0].clone()
   before.append(ref)
   if mode=='patch':
    for k,target in enumerate(sites):
     if target!=here:continue
     for key,off in [('identity',0),('relation',1),('code',2)]:
      last[:,names.index(key+str(k))]=ref[t.arange(n,device=h.device)^off]
   else:
    last[:,1]=ref
    for key,val in sources.items():last[:,names.index(key)]=val[start:start+n].to(h)
   z[:,-1]=last.flatten(0,1)
   return (z,)+out[1:] if isinstance(out,tuple) else z
  return apply
 handles=[net.layers[k].register_forward_hook(hook(k)) for k in sorted(set(i for i,j in sites))]
 try:s=arr(forward(np.repeat(np.arange(1792+start,1792+start+n),len(names)))).reshape(n,len(names),2)
 finally:
  for h in handles:h.remove()
 assert len(before)==len(set(map(tuple,sites)))
 return s,arr(t.stack(before,1))
size=8
for start in range(0,256,8):
 f=root/f'{mode}{start:03}.npz'
 if f.exists():continue
 while True:
  try:
   chunks=[experiment(j,size) for j in range(start,start+8,size)]
   break
  except t.cuda.OutOfMemoryError:
   if size==4:raise
   size=4
  gc.collect();t.cuda.empty_cache()
 s,x=[np.concatenate(q) for q in zip(*chunks)]
 save(f,ix=np.arange(start,start+8)+1792,x=x,size=np.array(size),**dict(zip(names,s.transpose(1,0,2))))
 print(mode,start+8,size,time.ctime())
print('COMPLETE',mode)
