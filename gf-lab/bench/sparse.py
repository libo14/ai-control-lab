import numpy as np, torch as t,json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
t.set_num_threads(1);y=np.arange(200)%2;out={};print(t.cuda.get_device_name())
for tag in ['main','q4']:
 for typ in ['','_z']:
  x=np.load('resume/'+tag+typ+'_full.npy');x=t.tensor(x if typ else x[::2,-1],device='cuda').float();assert len(x)==200
  res={};out[tag+typ]=res
  for fold in range(-1,10):
   tr=np.arange(120) if fold<0 else np.where(np.arange(200)//20!=fold)[0];te=np.arange(160,200) if fold<0 else np.arange(20*fold,20*fold+20)
   order=t.argsort((x[tr[y[tr]==1]].mean(0)-x[tr[y[tr]==0]].mean(0)).abs(),descending=True)[:50];a=x[:,order].cpu().numpy()
   for k in [1,2,5,10,20,50]:
    r=LogisticRegression(C=1,max_iter=1000).fit(a[tr,:k],y[tr]);p=r.predict_proba(a[te,:k])[:,1];res.setdefault(k,[]).append(dict(fold=fold,accuracy=float(((p>.5)==y[te]).mean()),auc=float(roc_auc_score(y[te],p)),scores=p.tolist(),indices=order[:k].tolist()))
  print(tag+typ,[(k,v[0]['accuracy'],round(np.mean([w['accuracy'] for w in v[1:]]),3)) for k,v in res.items()])
  json.dump(out,open('sparse.json','w'))