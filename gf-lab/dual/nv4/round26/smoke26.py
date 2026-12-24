"""Exercise the production hook code on an offline mock network."""
import torch as t,numpy as np,tempfile,time,os,json
from pathlib import Path
from cases26 import build,dump
t.set_num_threads(2); t.manual_seed(2026);t.set_grad_enabled(False)
class Layer(t.nn.Module):
 def __init__(self,i):
  super().__init__()
  self.is_block_boundary=i%6==0
 def forward(self,h,blocks,msg=None,mask=None):
  return h*.8+blocks.sum(-2)*.1+(msg*.1 if msg is not None else 0)
class Reader(t.nn.Module):
 def __init__(self):
  super().__init__();self.query=t.randn(12,4,2304);self.norm=t.nn.Identity()
 def forward(self,b,h,i):return (h+b[:,:,0])/2
class Net(t.nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=t.nn.ModuleList([Layer(i) for i in range(24)])
  self.message_input=Reader();self.norm=t.nn.Identity()
  self.lm_head=t.nn.Linear(2304,80);self.logit_softcap=t.nn.Identity()
 def final_input(self,b,h):return (h+.1*b.sum(-2),)
 def forward(self,h):
  blocks=h.unsqueeze(-2)[:,:,:0]
  for i in range(3):
   if i:
    prev,old=h,blocks
    h,blocks=pre,base
   for j in range(6 if i else 0,24 if i==2 else 18):
    if j==6:pre,base=h,blocks
    layer=self.layers[j]
    msg=self.message_input(old[:,:,2:],prev,j-6) if i and j<18 else None
    z=layer(h,blocks,msg,mask=True)
    if layer.is_block_boundary:blocks=t.cat([blocks,h.unsqueeze(-2)],-2)
    h=z
  return self.lm_head(self.final_input(blocks,h)[0][:,-1:])
m=net=Net()
wrap=lambda s:s
prep=lambda s:t.randn(len(s),3,2304)
ids=[0,1,2,3]
forward=net
src=Path('Ink26Run.py').read_text(encoding='utf8')
metrics=Path('Ink26Train.py').read_text(encoding='utf8')
with tempfile.TemporaryDirectory() as tmp:
 old=Path.cwd()
 try:
  os.chdir(tmp)
  diag,rel=build()
  exec(src[src.index('def save('):src.index('diag,rel=build()')])
  exec(src[src.index('def arr('):])
  for mode,step in [('letter',16),('word',4),('json',16)]:
   for i in range(0,128,step):dump(mode+str(i),[{'pred':-1}]*step)
  exec(metrics[metrics.index('def load(name)'):metrics.index('x,y,pred=summarize()')])
  x,y,p=summarize()
  assert x.shape==(192,11,2304)
  assert load('metrics')['lens'][-1]['maxdiff']==0
  print('PASS MOCK ONLY',x.shape)
 finally:os.chdir(old)
