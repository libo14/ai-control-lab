import json,numpy as np,zipfile
from pathlib import Path
import os
def compare(rows,x,recon=None,words=None):
 y=np.array([r['c']!=r['h'] for r in rows],float)
 probs=np.array([r['prob'] for r in rows])
 def norm(v):
  v=v.astype(float)-v[:600].mean(0);return v/np.sqrt((v[:600]**2).sum(1).mean())
 p=norm(np.c_[probs,np.sort(probs)])
 views={'output':p,'hidden':norm(x),'joint':np.c_[p,norm(x)]}
 for k,v in [('decoded',recon),('text',words)]:
  if v is not None:views[k]=norm(v);views[k+'_joint']=np.c_[p,norm(v)]
 scores={}
 for k,v in views.items():
  tr=v[:600];m=y[:600].mean();scores[k]=v[600:]@tr.T@np.linalg.solve(tr@tr.T+.1*np.eye(600),y[:600]-m)+m
 def rank(s):
  return np.argsort(-s,kind='stable')
 idx=np.random.default_rng(1729).integers(0,276,(10000,276))
 out={}
 for k in [14,28,55]:
  def count(s):return y[600:][idx][np.arange(len(idx))[:,None],np.argsort(-s[idx],kind='stable')[:,:k]].sum(1)
  ref=count(scores['output'])
  out[k]={n:[int(y[600:][rank(s)[:k]].sum()),np.quantile(count(s)-ref,[.025,.975]).tolist()] for n,s in scores.items()}
 return out
if __name__=='__main__':
 out={}
 for tag in ['mini','q4']:
  with zipfile.ZipFile('../Dual17-'+tag+'.zip') as z:
   with z.open(tag+'_hint.npy') as fp:x=np.load(fp)
   out[tag]=compare(json.loads(z.read(tag+'_pairs.json')),x)
 extras={}
 if Path('recon0.npy').exists():
  extras['recon']=np.vstack([np.load(f'recon{i}.npy') for i in (0,600)])
  from tf import tfidf
  s=[r['text'] for i in (0,600) for r in json.load(open(f'texts{i}.json'))]
  extras['words']=tfidf(s)
 out['7b']=compare(json.load(open('pairs21.json')),np.load('h21.npy'),**extras)
 Path('review.json').write_text(json.dumps(out,indent=2))
 for tag in out:print(tag,out[tag][28])
