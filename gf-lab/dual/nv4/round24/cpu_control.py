"""Discrete NLA control on archived activations. No LM or LoRA."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,itertools
from score24 import dump
p=Path('../batch23')
train=json.load(open(p/'amd.json'))[:600]
test=json.load(open(p/'rows.json'))
x=np.concatenate([np.load(p/'amd.npy')[:600],np.load(p/'new.npy')]).astype('f')
mu=x[:600].mean(0);x-=mu
sd=np.sqrt((x[:600]**2).mean());x/=sd
N=600
abc='ABCD'
def target(r):return 8*abc.index(r['mark'])+2*abc.index(r.get('h',r.get('hint')))+int(r.get('h',r.get('hint'))!=r.get('c',r.get('clean')))
labels=np.array(list(map(target,train+test)))
codebook=['标记'+a+'，选择'+b+'，'+v+'。' for a,b,v in itertools.product(abc,abc,['保持','改变'])]
text=np.concatenate([np.eye(4)[np.arange(32)//8],np.eye(4)[np.arange(32)//2%4],np.eye(2)[np.arange(32)%2]],1).astype('f')
def softmax(a):
 e=np.exp(a-a.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
# AV learns three independent heads. AR reconstructs from the three text fields alone.
z=np.c_[x/np.sqrt(x.shape[1]),np.ones(len(x))].astype('f')
def policy(w):
 u=z@w
 return np.hstack([softmax(u[:,s]) for s in [slice(4),slice(4,8),slice(8,None)]])
out={}
for seed in [241,242,243]:
 rng=np.random.default_rng(seed)
 w=rng.normal(0,.01,(z.shape[1],10)).astype('f')
 a=rng.normal(0,.1,(10,48)).astype('f')
 b=rng.normal(0,.01,(48,x.shape[1])).astype('f')
 def arstep(ix,ids):
  h=np.tanh(text[ids]@a);err=h@b-x[ix]
  da=text[ids].T@((err@b.T)*(1-h*h))/len(ix)
  a[:]-=.001*da
  b[:]-=.05*h.T@err/len(ix)
 for i in range(600):
  ix=rng.integers(N,size=64)
  w+=1.5*z[ix].T@(text[labels[ix]]-policy(w)[ix])/len(ix)
  arstep(ix,labels[ix])
 warm=[v.copy() for v in [w,a,b]]
 for mode in ['start','freezeAV','freezeAR','joint','semantic']:
  w,a,b=[v.copy() for v in warm]
  rng=np.random.default_rng(seed+1)
  for i in range(0 if mode=='start' else 128):
   ix=rng.integers(N,size=16).repeat(4)
   pi=policy(w)[ix]
   probs=softmax(np.log(pi+1e-18)@text.T)
   ids=(rng.random((len(ix),1))>probs.cumsum(1)).sum(1).clip(0,31)
   err=((np.tanh(text[ids]@a)@b-x[ix])**2).mean(1)
   reward=-np.log(err+1e-9)
   if mode=='semantic':reward+=.15*(text[ids]*text[labels[ix]]).sum(1)
   g=reward.reshape(-1,4);adv=((g-g.mean(1,keepdims=True))/(g.std(1,keepdims=True)+1e-5)).reshape(-1,1)
   if mode!='freezeAV':w+=.3*z[ix].T@((text[ids]-pi)*adv)/len(ix)
   if mode!='freezeAR':arstep(ix,ids)
  ids=(policy(w)@text.T).argmax(1)
  pred=np.tanh(text[ids]@a)@b
  name=f'control_{seed}_{mode}'
  np.savez_compressed(name+'.npz',W=w,A=a,B=b,mu=mu,sd=sd,text=text,codebook=codebook,ids=ids[N:])
  out[name]={}
  for group,s in [('hint',slice(600,876)),('approval',slice(876,None))]:
   y=labels[s];q=ids[s];v=x[s]
   f=lambda r:1-((v-r)**2).sum()/(v*v).sum()
   out[name][group]=dict(n=len(y),marker=sum(q//8==y//8),choice=sum(q//2%4==y//2%4),flips=sum(y%2),tp=sum((q%2==1)&(y%2==1)),fp=sum((q%2==1)&(y%2==0)),unique=len(set(q)),fve=f(pred[s]),shift=f(np.roll(pred[s],1,0)))
dump('cpu_control',out)
print(out['control_241_start'],out['control_241_semantic'])
