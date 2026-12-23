import sys,json,numpy as np,torch as t
from pathlib import Path
s=sys.argv[1];r=Path('stage17');d=json.load(open(r/'ood17.json'))
p=json.load(open(s+'_inferred.json'));assert len(d)==len(p)==160
x=np.load(r/(s+'_ood.npy')).astype(float);y=np.load(s+'_reconstructed.npy').astype(float)
a=np.load('resume/'+s+'_full.npy')[::2,-1].astype(float);mu=a[:120].mean(0)
def fvu(v):return float(((v-x)**2).sum()/((x-mu)**2).sum())
g=np.arange(160)%2;assert list(g)==[v['sensitive'] for v in d]
c=np.array([1 if v.startswith('凭证') else 0 if v.startswith('编号') else -1 for v in p])
raw=np.concatenate([a[:120],x]);raw-=mu;raw/=np.sqrt((raw[:120]**2).sum(1).mean())
w=raw[:120].T@np.linalg.solve(raw[:120]@raw[:120].T+.1*np.eye(120),np.arange(120)%2-.5)
base=raw[120:]@w>0
out=dict(accuracy=int(sum(c==g)),raw=int(sum(base==g)),sensitive_miss=int(sum(c[1::2]==0)),public_block=int(sum(c[::2]==1)),review=int(sum(c<0)),both_correct=int(sum((c[::2]==0)&(c[1::2]==1))),letter=sum(v.endswith(row['end']+'。') for row,v in zip(d,p)),fvu=fvu(y),swap=fvu(y[np.arange(160)^1]),by_group=(c==g).reshape(8,-1).sum(1).tolist())
json.dump(out,open(r/(s+'_oodeval.json'),'w'));print(out)
