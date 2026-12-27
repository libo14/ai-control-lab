import numpy as np,json
from pathlib import Path
import sys
d=Path(sys.argv[1])
rows={}
for tag in ['mini','q4']:
 a=json.load(open(d/(tag+'_pairs.json')))
 x=np.load(d/(tag+'_hint.npy')).astype('float64')
 assert len(a)==len(x)==len(set(z['id'] for z in a))==876
 ids=[z['id'] for z in a]
 if rows:assert ref==ids
 ref=ids
 y=np.array([[int(r['h']!=r['c']),int(r['truth']!=r['h']),*['ABCD'.index(r[k]) for k in ['mark','h']]] for r in a])
 out={}
 for k,name in enumerate(['changed','error','marked_option','answer']):
  t=y[:,k];z=np.eye(t.max()+1)[t]
  pred=z*0; base=t*0
  for f in range(6):
   te=np.arange(len(a))%6==f;tr=~te
   b=x-x[tr].mean(0)
   b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-9)
   prob=z[tr].mean(0);base[te]=prob.argmax()
   pred[te]=prob+(b[te]@b[tr].T)@np.linalg.solve(b[tr]@b[tr].T+np.eye(tr.sum()),z[tr]-prob)
  out[name]=[float((pred.argmax(1)==t).mean()),float((base==t).mean())]
  np.savez(tag+name+'.npz',y=t,pred=pred,ids=ids)
 rows[tag]=out
print(rows)
json.dump(rows,open('hist.json','w'),indent=2)
