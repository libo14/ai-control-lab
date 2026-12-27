from data30 import *
order,scores,y=init()
truth=y[-256:]
results={}
for mode in ('patch','feedback'):
 spec=json.loads((d/f'{mode}.json').read_bytes())
 blobs=[np.load(d/f'{mode}{i:03}.npz') for i in range(0,256,8)]
 def cat(k):return np.concatenate([b[k] for b in blobs])
 assert np.array_equal(cat('ix'),np.arange(1792,2048))
 base=cat('base');p=base.argmax(1)
 stats=dict(sites=spec['sites'],vs_fixed=int((p!=scores[-256:].argmax(1)).sum()),arms={})
 def logp(a):
  a=a.astype(float)
  return a-np.logaddexp(a[:,0:1],a[:,1:2])
 for arm in spec['arms']:
  z=cat(arm);q=z.argmax(1)
  assert z.shape==(256,2) and np.isfinite(z).all()
  stats['arms'][arm]=dict(correct=int(sum(q==truth)),flips=int(sum(q!=p)),lost=int(sum((q!=truth)&(p==truth))),gain=int(sum((q==truth)&(p!=truth))),delta=float(abs(z-base).max()),kl=float(np.mean(np.sum(np.exp(logp(base))*(logp(base)-logp(z)),axis=1))))
 if mode=='feedback':
  stats['vs_generated']={k:int(sum(cat(k).argmax(1)!=cat('generated').argmax(1))) for k in spec['arms']}
 results[mode]=stats
 for b in blobs:b.close()
vocab=json.loads(P('nla/meta.json').read_bytes())['vocab']
free=json.loads(P('nla/free.json').read_bytes())[-256:]
target=np.array([2*(r['depth']-1)+r['first'] for r in rows[-256:]])
def accuracy(ix):
 return dict(exact=int(sum(ix==target)),depth=int(sum(ix//2==target//2)),position=int(sum(ix%2==target%2)))
results['nla']=dict(valid=sum(a in vocab for a in free),free_exact=sum(a==vocab[b] for a,b in zip(free,target)),chance=32)
for step in (80,240):
 z=np.load(f'nla/score{step}.npz')
 ix=z['probs'][-256:].argmax(1)
 results['nla'][str(step)]=dict(**accuracy(ix),cos=float(z['recon_cos'][-256:].mean()),shuffle=float(z['permuted_cos'][-256:].mean()))
results['sae']={}
for width in (4096,8192):
 z=np.load(f'ink_{width}.npz');h=z['h']
 assert h.shape==(2048,width) and np.max((h>0).sum(1))<=8
 results['sae'][str(width)]=dict(fvu=float(z['fvu']),active=int(sum(z['train_use']>0)),l0=float((h[-256:]>0).sum(1).mean()))
with open('cases.jsonl','w') as out:
 for i,r in enumerate(rows[-256:]):
  print(json.dumps(dict(**r,logits=scores[1792+i].tolist(),description=vocab[ix[i]],free=free[i])),file=out)
write('audit.json',results);print('AUDIT',results)
