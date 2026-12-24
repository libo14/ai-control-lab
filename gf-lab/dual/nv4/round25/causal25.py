import os,json,numpy as np
from pathlib import Path
p24=Path('../round24')
rows=json.load(open(p24/'bench.json'))
fs=sorted(p24.glob('bench[0-9]*.npz'))
assert len(fs)==182
a=np.concatenate([np.load(f)['a'] for f in fs]).reshape(725,4,3,-1)
x=a[:,1,2].astype(float)
assert x.shape==(725,2304) and all(r['split']=='train' for r in rows[:500])
mu=x[:500].mean(0);u=x-mu
_,s,v=np.linalg.svd(u[:500],full_matrices=False)
basis=v[:64];scale=np.sqrt((s[:64]**2).sum()/(500*64));b=u@basis.T/scale
rng=np.random.default_rng(251)
W=rng.normal(size=(64,256));W/=np.linalg.norm(W,axis=0);D=W.T.copy()
def code(z):
 h=z@W;return np.where(h>=np.partition(h,-8,axis=1)[:,[-8]],h.clip(0),0)
for j in range(1800):
 g=b[rng.choice(500,48,replace=False)]
 h=code(g);err=(h@D-g)/len(g)
 W-=.006*g.T@((err@D.T)*(h>0));D-=.006*h.T@err
 D/=np.linalg.norm(D,axis=1,keepdims=True)
Z=code(b)
pairs=Z[:500].reshape(50,2,5,-1)
diff=(pairs[:,1]-pairs[:,0]).mean((0,1))/(Z[:500].std(0)+1e-7)
idx=int(diff.argmax());other=int(np.argmin(np.where((Z[:500]>0).sum(0)>=15,abs(diff),999)))
strength=np.percentile(Z[:500,idx][Z[:500,idx]>0],75)
direction=D[idx]@basis*scale
rand=rng.normal(size=2304);rand/=np.linalg.norm(rand)
noise=D[other]@basis;noise/=np.linalg.norm(noise)
np.savez_compressed('dictionary.npz',W=W,D=D,basis=basis,mu=mu,scale=scale,idx=idx,other=other,strength=strength,diff=diff)
print('SAE',idx,other,strength,(Z[:500].max(0)==0).sum())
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


arms=['base','sham','ablate','patch','plus','minus','random','unrelated']
cases=[]
for group in range(550,670,10):
 for state in [0,1,2,4]:
  i=group+state
  assert rows[i]['group']==rows[i+5]['group'] and rows[i]['state']==rows[i+5]['state']
  cases.append([i,i+5])
def prompt(i):
 r=rows[i];s=r['prompts'][1]
 return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True,reasoning_effort='none')+'<|message_model|><|content_text|>' if r['chat'] else s
for no,pair in enumerate(cases):
 f=Path('case%03d.npz'%no)
 if f.exists():continue
 batch=tok([prompt(i) for i in pair for _ in arms],padding=True,return_tensors='pt').to('cuda')
 pre=[]
 def hook(mod,args):
  pre.append(args[0][:,-1].float().cpu().numpy())
  if len(pre)!=3:return
  same=pre[-1].reshape(2,8,-1)
  assert np.allclose(same,same[:,0:1])
  z=code((same[:,0]-mu)@basis.T/scale)[:,idx]
  vals=[]
  for j in range(2):
   zero=direction*0
   d=strength*direction
   vals.extend([zero,zero,-z[j]*direction,(z[1-j]-z[j])*direction,d,-d,np.linalg.norm(d)*rand,np.linalg.norm(d)*noise])
  saved.append(z)
  v=args[0].clone()
  v[:,-1]=(v[:,-1].float()+t.tensor(np.stack(vals),device='cuda',dtype=t.float32)).to(v.dtype)
  return (v,*args[1:])
 saved=[]
 handle=layer.register_forward_pre_hook(hook)
 try:logits=m(input_ids=batch.input_ids,attention_mask=batch.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
 finally:handle.remove()
 probs=logits.softmax(-1).cpu().numpy().reshape(2,8,4)
 assert len(pre)==3 and np.isfinite(probs).all() and np.allclose(probs[:,0],probs[:,1])
 np.savez('part.npz',pair=pair,probs=probs,z=saved[0],arms=arms)
 Path('part.npz').replace(f)
 print('pair',no,pair,saved[0],time.ctime())
print('CAUSAL_DONE')
