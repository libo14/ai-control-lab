"""Exploratory controls for information already provided by the choice token."""
from pathlib import Path
import numpy as np,zipfile,json,io,re
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
def check(tag):
 z=zipfile.ZipFile('AMD28-'+tag+'.zip')
 def read(f):return z.read(tag+'/'+f)
 batches=[np.load(io.BytesIO(read(f'new{i:04}.npz'))) for i in range(96,672,8)]
 def cat(k):return np.concatenate([b[k] for b in batches])
 assert np.array_equal(cat('ix'),np.arange(96,672))
 pred=cat('a').argmax(1)
 states=cat('x')
 out={}
 for mode in ['last','multi']:
  x=(states[:,-1] if mode=='last' else states.reshape(576,-1)).astype(float)
  x-=x[:384].mean(0)
  y=unit(x[-96:])
  rec=unit(np.load(io.BytesIO(read('av'+mode+'generated.npz')))['recon'][-96:].astype(float))
  lines=json.loads(read('av'+mode+'_texts.json'))[-96:]
  matches=[re.search('选择([AB])',s) for s in lines]
  valid=np.array([bool(m) for m in matches])
  choice=np.array(['AB'.index(m[1]) if m else -1 for m in matches])
  gram=y@rec.T
  cos=gram.diagonal()
  ref=json.loads(read('av'+mode+'_report.json'))['generated']['cos']
  assert abs(cos.mean()-ref)<1e-5
  other=np.arange(96)//4
  mask=(choice[:,None]==choice)&(other[:,None]!=other)
  assert mask.any(1)[valid].all()
  swapped=(gram*mask).sum(1)/np.maximum(1,mask.sum(1))
  centers=unit(np.array([x[:384][pred[:384]==j].mean(0) for j in [0,1]]))
  cent=(y*centers[choice]).sum(1)
  rng=np.random.default_rng(28)
  ids=rng.integers(0,24,(5000,24))
  delta=cos-swapped
  out[mode]=dict(valid=int(sum(valid)),choice_match=int(sum(choice==pred[-96:])),cos=cos[valid].mean(),same_letter=swapped[valid].mean(),choice_center=cent[valid].mean(),gap=delta[valid].mean(),conditional_interval=np.quantile(np.nanmean(np.where(valid,delta,np.nan).reshape(24,4)[ids],axis=(1,2)),[.025,.975]).tolist())
 return out
if __name__=='__main__':
 results={t:check(t) for t in ['ink','q2','q4'] if Path('AMD28-'+t+'.zip').exists()}
 print(results)
 Path('choice_control.json').write_text(json.dumps(results,indent=2))

