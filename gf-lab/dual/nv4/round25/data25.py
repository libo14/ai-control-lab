import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json
base=Path('../../restored17')
def read(f):return json.loads(Path(f).read_text('utf8'))
def save(f,v):Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=1,default=lambda o:o.item(),allow_nan=False),'utf8')
main=read(base/'main.json')
ood=read(base/'stage17/ood17.json')
assert all(a['draft']==b['draft'] for a,b in zip(main[::2],main[1::2]))
draft=[r['draft'] for r in main[::2]+ood]
y=np.array([int(r['has_restricted']) for r in main[::2]]+[r['sensitive'] for r in ood])
assert np.array_equal(y,np.arange(360)%2)
groups=np.arange(360)//20
splits={'val':np.arange(120,160),'test':np.arange(160,200),'extra':np.arange(200,360)}
tr=np.arange(120)
def load(k):
 a=np.load(base/'resume'/f'{k}_full.npy')
 assert np.array_equal(a[::2],a[1::2])
 return np.concatenate([a[::2,-1],np.load(base/'stage17'/('mini_ood.npy' if k=='main' else 'q4_ood.npy'))]).astype(float)
def normalize(x,t=tr):
 v=x-x[t].mean(0)
 return v/np.sqrt((v[t]**2).sum(1).mean())
def pred(x,t=tr,label=y,reg=.1):
 v=normalize(x,t);w=v[t];u=label[t]
 return (v@w.T)@np.linalg.solve(w@w.T+reg*np.eye(len(t)),u-u.mean())+u.mean()
def metrics(p,i):
 t=y[i];z=p[i].clip(0,1);a=z>=.5;d=z[t==1,None]-z[t==0]
 return dict(n=len(t),correct=sum(t==a),miss=sum((t==1)&~a),fp=sum((t==0)&a),auc=(d>0).mean()+.5*(d==0).mean(),brier=((t-z)**2).mean())
