from data25 import *
x=load('main')
mu=x[tr].mean(0);u=x-mu
_,s,v=np.linalg.svd(u[tr],full_matrices=False)
basis=v[:64];scale=s[:64].dot(s[:64])**.5/(120*64)**.5
b=u@basis.T/scale
def fit(seed):
 rng=np.random.default_rng(seed)
 W=rng.normal(size=(64,256));W/=np.linalg.norm(W,axis=0);D=W.T.copy()
 def code(z):
  h=z@W;return np.where(h>=np.partition(h,-8,axis=1)[:,[-8]],h.clip(0),0)
 for j in range(1500):
  g=b[rng.choice(tr,32,replace=False)]
  h=code(g);err=(h@D-g)/len(g)
  W-=.006*g.T@((err@D.T)*(h>0));D-=.006*h.T@err
  D/=np.linalg.norm(D,axis=1,keepdims=True)
 z=code(b)
 effect=(z[1:120:2]-z[:120:2]).mean(0)/(z[tr].std(0)+1e-6)
 idx=int(effect.argmax());other=int(np.argmin(np.where((z[tr]>0).sum(0)>=10,abs(effect),999)))
 direction=D[idx]@basis*scale
 unit=direction/np.linalg.norm(direction)
 random=rng.normal(size=x.shape[1]);random/=np.linalg.norm(random)
 noise=D[other]@basis;noise/=np.linalg.norm(noise)
 delta=z[np.arange(len(y))^1,idx]-z[:,idx]
 change=z[:,idx,None]*direction
 mods={'ablate':-change,'patch':delta[:,None]*direction,'steer':np.ones((360,1))*np.percentile(z[tr,idx],90)*direction,'random':-np.linalg.norm(change,axis=1)[:,None]*random,'unrelated':-np.linalg.norm(change,axis=1)[:,None]*noise}
 reps={'raw':x,'pca8':b[:,:8],'pca64':b,'sae':z,'feature':z[:,[idx]]}
 scores={k:pred(a) for k,a in reps.items()}
 for k,d in mods.items():scores[k]=pred(np.vstack([x[:120],(x+d)[120:]]))
 results={}
 for k,i in splits.items():
  fve=lambda a:1-((u[i]-a)**2).sum()/(u[i]**2).sum()
  results[k]=dict(saeFVE=fve(z[i]@D@basis*scale),pcaFVE=fve(b[i,:8]@basis[:8]*scale),L0=(z[i]>0).sum(1).mean(),active=(z[i,idx]>0).sum(),metrics={n:metrics(p,i) for n,p in scores.items()},flips={n:int(((scores[n][i]>=.5)!=(scores['raw'][i]>=.5)).sum()) for n in mods})
 np.savez_compressed(f'sae{seed}.npz',W=W,D=D,mu=mu,basis=basis,scale=scale,idx=idx,other=other,random_dir=random,z=z,**scores)
 return dict(feature=idx,control=other,dead=sum(z[tr].max(0)==0),results=results)
d={str(seed):fit(seed) for seed in [251,252,253]}
save('sae.json',d)
for k,v in d.items():print(k,v['feature'],v['dead'],v['results']['extra'])
