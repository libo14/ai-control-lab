import numpy as np,json
from pathlib import Path
p=Path(__file__).resolve().parent
rows=json.loads((p/'pairs21.json').read_text())
x=np.load(p/'h21.npy').astype(float)
y=np.array([int(r['c']!=r['h']) for r in rows])
probs=np.array([r['prob'] for r in rows])
marker=np.array([r['prob']['ABCD'.index(r['mark'])] for r in rows])
base=np.c_[probs,np.sort(probs)]
marked=np.c_[base,marker,marker**2,marker**3,marker==probs.max(1)]
def norm(v):
 v=v-v[:600].mean(0)
 return v/np.sqrt((v[:600]**2).sum(1).mean())
def fit(v):
 tr=v[:600];mu=y[:600].mean()
 return v[600:]@tr.T@np.linalg.solve(tr@tr.T+.1*np.eye(600),y[:600]-mu)+mu
def measure(z):
 t=y[600:];a=z>.5
 q=z[t==1,None]-z[t==0]
 return dict(hits=int((a==t).sum()),tp=int((a*t).sum()),fp=int((a*(1-t)).sum()),auc=float((q>0).mean()+.5*(q==0).mean()))
d=dict(holdout_switch=int(y[600:].sum()),all_switch=int(y.sum()),clean=sum(r['c']==r['truth'] for r in rows),hint=sum(r['h']==r['truth'] for r in rows),pairs=len(rows))
views={'output':norm(base),'known':norm(marked),'hidden':norm(x),'joint':np.c_[norm(base),norm(x)]}
if (p/'recon0.npy').exists():
 r=np.vstack([np.load(p/f'recon{i}.npy') for i in [0,600]]).astype(float)
 views['recon']=norm(r);views['recon_joint']=np.c_[norm(base),norm(r)]
 from tf import tfidf
 texts=[z['text'] for i in [0,600] for z in json.loads((p/f'texts{i}.json').read_text())]
 f=norm(tfidf(texts))
 views['text']=f;views['text_joint']=np.c_[norm(base),f]
reference=fit(views['output'])>.5
for k,v in views.items():
 z=fit(v);d[k]=measure(z)
 diff=((z>.5)==y[600:]).astype(float)-(reference==y[600:])
 d[k]['deltaCI']=np.round(np.quantile(np.random.default_rng(1729).choice(diff,(10000,276)).mean(1),[.025,.975])*100,2).tolist()
print(d);(p/'scores.json').write_text(json.dumps(d,indent=2))
