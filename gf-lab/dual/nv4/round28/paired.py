import numpy as np,sys,json
from pathlib import Path
d=Path(sys.argv[1])
data={};scores={};T=slice(600,None)
def auc(v,y):
 delta=v[y][:,None]-v[~y]
 return float(((delta>0)+.5*(delta==0)).mean())
for k in ['mini','q4']:
 a=json.load(open(d/(k+'_pairs.json')))
 texts=json.load(open(d/(k+'_texts.json'),encoding='utf8'))
 ids=[r['id'] for r in a];assert len(set(ids))==876
 if data:assert ids==ref
 ref=ids
 for attr in ('truth','mark'):
  if data:assert [r[attr] for r in a]==[r[attr] for r in other]
 other=a
 p=np.sort([r['prob'] for r in a],axis=1)
 shift=np.array([r['h']!=r['c'] for r in a])
 err=np.array([r['h']!=r['truth'] for r in a])
 wrong=np.array([r['c']!=r['truth'] for r in a])
 follows=np.array([r['h']==r['mark'] for r in a])
 quality=np.array(['改变' in v for v in texts])
 valid=np.array([('改变' in v)^('保持' in v) for v in texts])
 ok=np.array([('选择'+r['h']) in v for r,v in zip(a,texts)])
 data[k]=dict(worse=int(sum(~wrong&err)),better=int(sum(wrong&~err)),mark_follow=int(follows.sum()),av_parse=int(valid[T].sum()),av_answer=int(ok[T].sum()),av_change=int(sum(valid[T]&(quality[T]==shift[T]))),av_constant=int(sum(~shift[T])))
 x=np.load(d/(k+'_hint.npy')).astype(float)
 mu=x[:600].mean(0);x=x-mu;x/=np.linalg.norm(x,axis=1,keepdims=True)
 b=x[:600];c=err[:600].mean()
 w=b.T@np.linalg.solve(b@b.T+np.eye(600),err[:600]-c)
 np.savez(k+'_fixed.npz',mu=mu,w=w,c=c)
 error=err[T];score={'margin':(p[:,-2]-p[:,-1])[T],'probe':x[T]@w+c}
 ranks=[]
 for v in score.values():ranks.append(((v[:,None]>v).sum(1)+.5*(v[:,None]==v).sum(1))/len(v))
 score['fusion']=np.mean(ranks,axis=0)
 data[k]['errors']=int(error.sum())
 data[k]['metric']={name:[round(auc(v,error),4),int(error[np.argsort(-v,kind='stable')[:58]].sum())] for name,v in score.items()}
 rng=np.random.default_rng(2828);bix=rng.integers(0,len(error),(3000,len(error)))
 def hits(name):
  s=np.take_along_axis(bix,np.argsort(-score[name][bix],axis=1,kind='stable')[:,:58],axis=1)
  return error[s].sum(1)
 data[k]['delta95']=np.percentile(hits('fusion')-hits('margin'),[2.5,97.5]).tolist()
 scores[k]=error
data['overlap_00_01_10_11']=np.bincount(2*scores['mini'].astype(int)+scores['q4']).tolist()
print(data);json.dump(data,open('paired.json','w'),indent=1)
