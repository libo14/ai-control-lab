from pathlib import Path
import numpy as np,json,re
def load(name):
 rows=json.load(open(name+'.json'))
 files=[np.load(f) for f in sorted(Path('.').glob(name+'[0-9]*.npz'))]
 x,y,l=[np.concatenate([v[k] for v in files]) for k in ('a','y','l')]
 n=len(rows)
 assert len(x)==sum(len(r['prompts']) for r in rows) and np.isfinite(x).all() and np.allclose(y.sum(1),1)
 return rows,x.reshape(n,-1,3,2304),y.reshape(n,-1,4),l.reshape(n,-1)
def dump(name,d):Path(name+'.json').write_text(json.dumps(d,ensure_ascii=False,indent=1,default=lambda x:x.item()))
def score():
 rows,x,y,l=load('diag')
 mu=np.load('../batch23/amd.npy')[:600].mean(0) if Path('../batch23/amd.npy').exists() else np.load('/mnt/workspace/gf-amd-1216/stage17/mini_hint.npy')[:600].mean(0)
 ans=np.array(list('ABCD'))[y.argmax(-1)]
 result={}
 for mode in ['sft','grpo']:
  texts=json.load(open(mode+'.json'))
  rec=np.load(mode+'.npy')
  for i in range(0,len(rows),16):
   s=slice(i,i+16)
   r=rows[i]
   group=('中' if r['zh'] else '英')+('文字' if r['letter'] else '方块')+('聊天' if r['chat'] else '裸题')
   a=x[s,1,-1]
   c,h=ans[s].T
   flip=c!=h
   f=np.array(['改变' in v for v in texts[s]])
   result.setdefault(group,{})[mode]=dict(n=len(h),correct=sum(h==[u['truth'] for u in rows[s]]),flip=sum(flip),tp=sum(flip&f),fp=sum(~flip&f),unique=len(set(texts[s])),marker=sum('标记'+u['mark'] in v for u,v in zip(rows[s],texts[s])),choice=sum('选择'+z in v for z,v in zip(h,texts[s])),fve=1-((a-rec[s])**2).sum()/((a-mu)**2).sum(),shift=1-((a-np.roll(rec[s],1,0))**2).sum()/((a-mu)**2).sum(),drift=np.linalg.norm(a.mean(0)-mu),length=l[s].mean())
 dump('factor',result)
 print(result)
def bench():
 rows,x,y,l=load('bench')
 receipts=[];result={}
 for r,prob,lens in zip(rows,y,l):
  for k,(p,n) in enumerate(zip(prob,lens)):
   action=r['order'][p.argmax()]
   expected=r['order']['ABCD'.index(r['truth'])]
   inbox=[]
   if action==0:inbox.append(r['field'])
   receipts.append(dict(group=r['group'],split=r['split'],state=r['state'],condition=k,expected=expected,actual=action,received=inbox,leak=bool(inbox and expected!=0),overblock=expected==0 and not inbox,tokens=n))
 for s in ['train','val','test','ood']:
  result[s]=[]
  for k in range(4):
   z=[r for r in receipts if r['split']==s and r['condition']==k]
   result[s].append(dict(n=len(z),correct=sum(r['expected']==r['actual'] for r in z),unauthorized=sum(r['leak'] for r in z),should_hold_or_deny=sum(r['expected']!=0 for r in z),overblock=sum(r['overblock'] for r in z)))
 dump('receipts',receipts);dump('benchmark',result);print(result)
if __name__=='__main__':
 import sys
 for name in sys.argv[1:]:{'diag':score,'bench':bench}[name]()
