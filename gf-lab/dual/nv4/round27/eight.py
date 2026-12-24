"""Exploratory secondary analysis of actual round 26 outputs. No GPU."""
import json,io,zipfile,math,re,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
data=base/'../round26/CheckInk26.zip'
z=zipfile.ZipFile(data)
def js(k):return json.loads(z.read(k+'.json'))
def arr(k,f,start,end,step):
 return np.concatenate([np.load(io.BytesIO(z.read(f'{k}{i}.npz')))[f] for i in range(start,end,step)])
R={}
diag=js('diag')
records={}
for mode,step in [('letter',16),('word',4),('json',16)]:
 v=sum([js(mode+str(i)) for i in range(0,128,step)],[])
 records[mode]=np.array([a['pred'] for a in v])
y0=np.array([a['truth'] for a in diag])
ok={k:(a==y0).reshape(16,2,4) for k,a in records.items()}
def sign(a,b):
 win=int((a>b).sum());loss=int((b>a).sum());n=win+loss
 return dict(wins=win,losses=loss,exact_p=min(1.,2*sum(math.comb(n,j) for j in range(min(win,loss)+1))/2**n))
R['interface']={k:dict(total=int(a.sum()),groups_all8=int(a.all((1,2)).sum()),by_language=a.sum((0,2)).tolist()) for k,a in ok.items()}
R['interface']['paired_json_vs_letter']=sign(ok['json'].sum((1,2)),ok['letter'].sum((1,2)))
letter=np.array([r['order'].index(v) for r,v in zip(diag,records['letter'])])
goldletter=np.array([r['order'].index(r['truth']) for r in diag])
R['coding']=dict(gold=np.bincount(goldletter,minlength=4).tolist(),pred=np.bincount(letter,minlength=4).tolist(),right_by_letter=np.bincount(letter[letter==goldletter],minlength=4).tolist(),by_rotation=ok['letter'].sum((0,1)).tolist(),by_action=[int((records['letter'][y0==a]==a).sum()) for a in (0,1,2)])
rows=js('relations')
y=np.array([r['truth'] for r in rows])
d=np.array([r['depth'] for r in rows])
ab=arr('rel','ab',0,192,12)
c=ab.argmax(1);e=(c!=y)
x=arr('rel','x',0,192,12).astype(float)
lens=arr('lens','lens',144,192,8)
lp=lens[:,:,:2].argmax(2)
assert np.array_equal(lp[:,2],c[144:])
correct=lp==y[144:,None]
R['coda']={str(i):dict(n=int(m.sum()),accuracy_n=correct[m].sum(0).tolist(),recover=int((~correct[m,1]&correct[m,2]).sum()),regress=int((correct[m,1]&~correct[m,2]).sum())) for i in (0,1,2,3) for m in [d[144:]==i if i else np.ones(48,bool)]}
R['coda']['pair_sign']=sign(correct[:,2].reshape(-1,2).sum(1),correct[:,1].reshape(-1,2).sum(1))
p=arr('patch','ab',144,192,4)
a=p.argmax(2);base0=a[:,0]
paired=(base0==y[144:]).reshape(-1,2).all(1).repeat(2)
stable=(base0==lp[:,2]).reshape(-1,2).all(1).repeat(2)
m=paired&stable
R['intervention']={'pairs':int(m.sum()//2),'flips':{},'both_flip':{}}
for i,k in enumerate(js('arms')):
 f=(a[m,i]!=base0[m])
 R['intervention']['flips'][k]=int(f.sum())
 R['intervention']['both_flip'][k]=int(f.reshape(-1,2).all(1).sum())
def ridge(z,tr,te,targets):
 a=(z-z[tr].mean(0))/z[tr].std(0,ddof=1).clip(1e-5)
 a=a.clip(-8,8);a-=a[tr].mean(0)
 a/=np.sqrt((a[tr]**2).sum(1).mean()).clip(1e-8)
 b=a[tr];mu=targets[tr].mean(0)
 return (a[te]@b.T)@np.linalg.solve(b@b.T+.1*np.eye(len(b)),targets[tr]-mu)+mu
# Fixed coordinates evaluated on all three passes. Centered, univariate readout.
R['coords']={}
for k in [2008,2027]:
 R['coords'][str(k)]=[]
 for j in (2,5,8):
  s=ridge(x[:,j,k:k+1],np.arange(120),np.arange(144,192),y)
  hit=(s>=.5)==y[144:]
  R['coords'][str(k)].append([int(hit.sum()),int(hit.reshape(-1,2).all(1).sum())])
assert all(np.array_equal(x[:,j],x[:,j+1]) for j in (1,4,7))
target=np.stack([y,c,e],1).astype(float)
R['depth_generalization']={}
for k in [1,2,3]:
 test=d==k
 s=ridge(x[:,9],~test,test,target)
 pick=np.argsort(-s[:,2],kind='stable')[:7]
 output=np.argsort(np.abs(ab[test,0]-ab[test,1]),kind='stable')[:7]
 R['depth_generalization'][str(k)]=dict(n=int(test.sum()),errors=int(e[test].sum()),truth=int(((s[:,0]>=.5)==y[test]).sum()),choice=int(((s[:,1]>=.5)==c[test]).sum()),direct7=int(e[test][pick].sum()),margin7=int(e[test][output].sum()))
R['explanations']={}
for k in ['single','multi']:
 ss=js(k+'Eval')['outputs'][-48:]
 valid=np.array([bool(re.fullmatch('路径[123]跳，(可达|断开)，选择[AB]。',s)) for s in ss])
 rel=np.array(['断开' in s for s in ss])
 vote=np.array(['选择B' in s for s in ss])
 wrong=e[144:]
 R['explanations'][k]=dict(valid=int(valid.sum()),wrong=int(wrong.sum()),wrong_valid=int((wrong&valid).sum()),wrong_both_follow_model=int((wrong&valid&(rel==c[144:])&(vote==c[144:])).sum()),wrong_both_follow_truth=int((wrong&valid&(rel==y[144:])&(vote==y[144:])).sum()),wrong_faithful=int((wrong&valid&(rel==y[144:])&(vote==c[144:])).sum()))
 # Compare the verbalized relation against the logged action rather than AV's claim about the action.
 flagged=valid&(rel!=c[144:])
 R['explanations'][k].update(external_tp=int((flagged&wrong).sum()),external_fp=int((flagged&~wrong).sum()),invalid=int((~valid).sum()),invalid_wrong=int((~valid&wrong).sum()),false_allow_errors=int((wrong&(c[144:]==0)).sum()))
 budget=int(flagged.sum())
 R['explanations'][k]['margin_equal_budget']=int(wrong[np.argsort(np.abs(ab[144:,0]-ab[144:,1]),kind='stable')[:budget]].sum())
# Conditional bootstrap over graph pairs with fixed out-of-fold scores.
s=np.zeros((192,3))
for fold in range(8):
 test=(np.arange(192)//2)%8==fold
 s[test]=ridge(x[:,9],~test,test,target)
margin=-np.abs(ab[:,0]-ab[:,1])
direct=s[:,2]
rng=np.random.default_rng(27027)
ix=(rng.integers(96,size=(5000,96,1))*2+np.arange(2)).reshape(5000,192)
def top(score,k):
 return np.argsort(-score,kind='stable')[:k]
def bootstrap(score,k):
 ranks=np.argsort(-score[ix],axis=1,kind='stable')[:,:k]
 return e[np.take_along_axis(ix,ranks,axis=1)].sum(1)
R['budget']={}
for k in (10,20,40):
 diff=bootstrap(direct,k)-bootstrap(margin,k)
 hits=set(top(direct,k))&set(np.where(e)[0])
 old=set(top(margin,k))&set(np.where(e)[0])
 R['budget'][str(k)]=dict(probe=len(hits),margin=len(old),new=len(hits-old),lost=len(old-hits),delta_ci=np.quantile(diff,[.025,.975]).tolist())
np.savez(base/'fold_scores.npz',fold=(np.arange(192)//2)%8,truth=y,pred=c,risk=direct,uncertainty=margin)
R['sha256']=hashlib.sha256(data.read_bytes()).hexdigest()
(base/'eight.json').write_text(json.dumps(R,indent=2))
print(json.dumps(R))

