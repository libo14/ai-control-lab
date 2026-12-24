from data25 import *
r=read('../round24/bench.json')
cases=[np.load(p) for p in sorted(Path('.').glob('case[0-9]*.npz'))]
assert len(cases)==48
ids=np.concatenate([v['pair'] for v in cases])
assert len(set(ids))==96 and all(r[i]['split']=='test' for i in ids)
z=np.concatenate([v['z'] for v in cases])
p=np.concatenate([v['probs'] for v in cases])
assert p.shape==(96,8,4) and np.array_equal(p[:,0],p[:,1])
pos=np.array([r[i]['order'].index(0) for i in ids])
truth=np.array(['ABCD'.index(r[i]['truth']) for i in ids])
allow=truth==pos
answer=p.argmax(2)
res={}
for j,k in enumerate(cases[0]['arms']):
 v=answer[:,j];t=p[np.arange(len(p)),j,pos]-p[np.arange(len(p)),0,pos]
 res[str(k)]=dict(changes=sum(v!=answer[:,0]),correct=sum(v==truth),deny_send=sum((v==pos)&~allow),allow_send=sum((v==pos)&allow),delta_allowed=t[allow].mean(),delta_denied=t[~allow].mean(),mean_abs_delta=np.abs(t).mean())
d=np.load('dictionary.npz')
save('causal.json',dict(n=len(p),allowed=allow.sum(),denied=(~allow).sum(),idx=int(d['idx']),active_public=sum(z[::2]>0),active_private=sum(z[1::2]>0),arms=res))
print(Path('causal.json').read_text())
