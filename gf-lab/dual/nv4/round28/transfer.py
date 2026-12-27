import io,zipfile,json,torch as t,numpy as np
from pathlib import Path as P
t.set_num_threads(3)
w=zipfile.ZipFile('../round26/Ink26Results.zip')
a=zipfile.ZipFile('../round27/Ink27Results.zip')
rows=json.loads(a.read('cases.json'))
x=t.tensor(np.concatenate([np.load(io.BytesIO(a.read('base%d.npz'%i)))['x'] for i in range(0,96,8)])).float()
y=t.tensor([r['y'] for r in rows]);rev=t.tensor([r['reverse'] for r in rows])
report={}
for j in range(3):
 for seed in [261,262,263]:
  key=f'L{j}_{seed}'
  d=t.load(io.BytesIO(w.read('probe/'+key+'.pt')),map_location='cpu',weights_only=True)
  z=((x[:,j]-d['mu'])/d['sd']).clamp(-8,8)
  h=t.nn.functional.linear(z,**d['encoder']).relu()
  v,i=h.topk(16);c=t.zeros_like(h).scatter(1,i,v)
  rec=t.nn.functional.linear(c,**d['decoder'])
  obj={'fve':float(1-(rec-z).square().sum()/z.square().sum())}
  for name,u in [('raw',z),('sae',c)]:
   p=d[name];s=((u-p['center'])/p['scale'])@p['w']
   obj[name]=[int(((s[r]>=0)==y[r]).sum()) for r in [rev==0,rev==1]]
   assert t.isfinite(s).all()
   obj[name+'_swap_consistency']=int(((s>=0).view(-1,4)[:,:2]==(s>=0).view(-1,4)[:,2:]).sum())
  report[key]=obj
  print(key,obj['raw'],obj['sae'],round(obj['fve'],3))
  np.savez(key+'.npz',scores=s.numpy(),codes=c.numpy())
json.dump(report,open('sae_transfer.json','w'),indent=2)
