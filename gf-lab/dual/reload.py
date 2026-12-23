import torch as t,numpy as np,sys,json,math
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch import nn
from safetensors.torch import save_file

from safetensors.torch import load_file
t.set_grad_enabled(False)
tag=sys.argv[1];root='dual21/'+tag
av=load_file(root+'_avfree.safetensors',device='cuda:0')
ar=load_file(root+'_ar.safetensors',device='cuda:0')
raw=np.load(sys.argv[2] if len(sys.argv)>2 else 'resume/'+tag+'_full.npy')
if raw.ndim==3:raw=raw[::2,-1]
x=(t.as_tensor(raw,device='cuda').float()-av['mu'])/av['sd']
assert x.ndim==2 and x.shape[1]==av['down'].shape[1] and t.isfinite(x).all()
tok=AutoTokenizer.from_pretrained('qwen');m=AutoModelForCausalLM.from_pretrained('qwen',dtype=t.bfloat16).cuda().eval().requires_grad_(False);last=m.model.layers[-1];print(type(last),type(last.self_attn));e=m.model.embed_tokens;dim=e.weight.shape[1]
class Low(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.a=nn.Linear(base.in_features,8,bias=False);self.b=nn.Linear(8,base.out_features,bias=False);nn.init.zeros_(self.b.weight)
 def forward(self,v):return self.base(v)+self.b(self.a(v.float())).to(v.dtype)
for key in ['q_proj','v_proj']:setattr(last.self_attn,key,Low(getattr(last.self_attn,key)).cuda())
# Cache frozen prefix and description states immediately before the last full attention layer.
class Captured(Exception):pass
def capture(tokens,mask):
 stash={}
 def hook(mod,args,kw):
  stash.update(kw);stash['hidden_states']=args[0] if args else kw['hidden_states'];raise Captured
 h=last.register_forward_pre_hook(hook,with_kwargs=True)
 try:m.model(input_ids=tokens,attention_mask=mask,use_cache=False)
 except Captured:pass
 finally:h.remove()
 return stash


for n,v in last.named_parameters():
 if v.requires_grad:v.copy_(av[n])
def enc(x):return (x@av['down'].T)@av['up'].T
scale=av['scale']
prompt='草稿用途及项目：';pre=tok(prompt,return_tensors='pt').input_ids.cuda();p=pre.shape[1];tok.padding_side='right';end=tok.eos_token_id
def modify(a,kwargs,v):
 h=a.clone();h[:,p-1]+=(enc(v)*scale).to(h.dtype);o=last(h,**kwargs);return m.model.norm(o[0] if isinstance(o,tuple) else o)
with t.no_grad():
 def gen(a):
  seq=pre.expand(len(a),-1);done=t.zeros(len(a),dtype=t.bool,device='cuda')
  for step in range(15):
   kw=capture(seq,t.ones_like(seq));o=modify(kw.pop('hidden_states'),kw,a);z=m.lm_head(o[:,-1]).argmax(-1);z[done]=end;done|=z==end;seq=t.cat([seq,z[:,None]],1)
   if done.all():break
  return tok.batch_decode(seq[:,p:],skip_special_tokens=True)

 outputs=[]
 for i in range(0,len(x),40):outputs+=gen(x[i:i+40])
 def feat(txt):
  b=tok(txt,padding=True,return_tensors='pt').to('cuda');return nn.functional.normalize((e(b.input_ids).float()*b.attention_mask[...,None]).sum(1))


 y=((feat(outputs)-ar['center'])@ar['basis'].T)@ar['coeff']
 if len(sys.argv)>2:
  json.dump(outputs,open(tag+'_inferred.json','w'),ensure_ascii=False)
  np.save(tag+'_reconstructed.npy',(y*ar['sd']+ar['mean']).cpu().numpy())
 else:
  original=json.load(open(root+'_texts.json'));result=json.load(open(root+'_result.json'))
  same=sum(a==b for a,b in zip(outputs,original))
  fvu=float((y[160:]-x[160:]).square().sum()/x[160:].square().sum())
  print(tag,same,fvu);assert same==200 and abs(fvu-result['fvu'])<1e-5
  json.dump(dict(tag=tag,match=same,fvu=fvu),open(root+'_reload.json','w'))
