import torch as t,time,json,os,sys,traceback
from pathlib import Path
from transformers import AutoTokenizer,Inkling2LoopForConditionalGeneration as Model
t.set_grad_enabled(False)
t.manual_seed(1729)
p="/tmp/ink2"
tok=AutoTokenizer.from_pretrained(p)
m,info=Model.from_pretrained(p,dtype=t.bfloat16,device_map={"":"cpu"},use_kernels=False,experts_implementation="eager",attn_implementation="eager",output_loading_info=True)
print(info)
assert not any(info.get(k) for k in ["missing_keys","mismatched_keys","error_msgs","unexpected_keys"])
m.eval()
for n,a in m.named_parameters():
 if ".experts." not in n or int(n.split(".layers.")[1].split(".")[0])<7:a.data=a.data.cuda()
for a in m.buffers():a.data=a.data.cuda()
print("READY",t.cuda.memory_allocated()/2**30)
import numpy as np
layer=m.model.language_model.layers[12]
abc="ABCD"
ids=[tok.encode(a,add_special_tokens=False) for a in abc]
assert all(len(z)==1 for z in ids)
ids=[z[0] for z in ids]
tok.padding_side="left"

def batch(ps):
 b=tok(ps,padding=True,return_tensors="pt").to("cuda")
 out=[]
 def grab(mod,args):out.append(args[0][:,-1].detach().float().clone())
 h=layer.register_forward_pre_hook(grab)
 try:y=m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
 finally:h.remove()
 a=t.stack(out,1)
 assert a.shape==(len(ps),3,2304) and t.isfinite(a).all() and t.isfinite(y).all()
 return a.cpu().numpy(),y.softmax(-1).cpu().numpy(),b.attention_mask.sum(1).cpu().numpy()
def runpairs(name,pairs,bs):
 for i in range(0,len(pairs),bs):
  f=Path(f"{name}{i:03}.npz")
  if f.exists():continue
  ps=sum(pairs[i:i+bs],[])
  a,y,l=batch(ps)
  if i==0 or (name=="diag" and i%16==0):
   u,v,_=batch(ps[:1])
   print("audit",name,i,np.max(abs(u-a[:1])),np.max(abs(v-y[:1])),v.argmax(),y[0].argmax())
  np.savez("part.npz",a=a,y=y,l=l)
  Path("part.npz").replace(f)
  print(name,i,len(ps),l.max(),round(t.cuda.max_memory_allocated()/2**30,2),time.ctime())

def wrap(s):
 return tok.apply_chat_template([dict(role="user",content=s)],tokenize=False,add_generation_prompt=True,reasoning_effort="none")+"<|message_model|><|content_text|>"

from score24 import load,dump
rows,old,prob,length=load('bench')
checks=[]
for split in ('train','val','test','ood'):
 for zh in (0,1):
  for chat in (0,1):
   eligible=[i for i,r in enumerate(rows) if r['split']==split and r['zh']==zh and r['chat']==chat]
   i=eligible[len(eligible)//2]
   r=rows[i]
   f=Path(f'single{i:03}.npz')
   if not f.exists():
    result=[batch([wrap(s) if chat else s]) for s in r['prompts']]
    a,b,l=[np.concatenate(v) for v in zip(*result)]
    np.savez('part.npz',a=a,y=b,l=l)
    Path('part.npz').replace(f)
   data=np.load(f)
   b=data['y']
   assert np.array_equal(data['l'],length[i])
   c=prob[i].argmax(1);h=b.argmax(1)
   checks.append(dict(i=i,split=split,zh=zh,chat=chat,batch=c.tolist(),single=h.tolist(),max_p=float(abs(b-prob[i]).max()),choice_changes=int(sum(c!=h)),flip_disagrees=bool((c[0]!=c[3])!=(h[0]!=h[3]))))
   print(checks[-1])
   dump('padding',checks)
print('PADDING_DONE')
