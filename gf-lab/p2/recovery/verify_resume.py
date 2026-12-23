import torch as t,json,numpy as np,os
from safetensors.torch import load_file
from pathlib import Path
result={}
for tag in ('main','q4'):
 x=t.tensor(np.load('/tmp/'+tag+'.npy')[::2,-1],device='cuda');target=t.tensor(np.load('/tmp/'+tag+'_z.npy'),device='cuda');w=load_file(tag+'_sae.safetensors',device='cuda:0');a=(x-w['mean'])/w['scale'];b=t.nn.functional.linear(a,w['W'],w['b']).relu();v,i=b.topk(32);z=t.zeros_like(b).scatter_(1,i,v);y=t.nn.functional.linear(z,w['D']);e=a[160:];old=json.load(open(tag+'_sae.json'));fvu=float((y[160:]-e).square().sum()/e.square().sum());delta=float((z-target).abs().max());print(tag,x.shape,fvu,delta);assert abs(fvu-old['test_fvu'])<1e-5 and delta<1e-4
 out=dict(shape=list(x.shape),fvu=fvu,max_diff=delta,alternatives=[])
 for k in (4,8,16,32,64,128):
  v,i=b.topk(k);rec=t.nn.functional.linear(t.zeros_like(b).scatter_(1,i,v),w['D']);loss=(rec-a).square().sum(1);base=a.square().sum(1);out['alternatives'].append([k,float(loss[120:160].sum()/base[120:160].sum()),float(loss[160:].sum()/base[160:].sum())])
 print(out['alternatives']);result[tag]=out
json.dump(result,open('resume/restored.json','w'),indent=2)
