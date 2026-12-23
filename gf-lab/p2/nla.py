import torch as t,numpy as np,sys,json,math
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch import nn
from safetensors.torch import save_file
t.manual_seed(1729);tag=sys.argv[1];x=t.tensor(np.load('/tmp/'+tag+'.npy')[::2,-1],device='cuda');mu=x[:120].mean(0);sd=(x[:120]-mu).square().mean().sqrt();x=(x-mu)/sd;d=x.shape[1]
tok=AutoTokenizer.from_pretrained('qwen');m=AutoModelForCausalLM.from_pretrained('qwen',dtype=t.bfloat16).cuda().eval().requires_grad_(False);last=m.model.layers[-1];print(type(last),type(last.self_attn));e=m.model.embed_tokens;dim=e.weight.shape[1]
class Low(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.a=nn.Linear(base.in_features,8,bias=False);self.b=nn.Linear(8,base.out_features,bias=False);nn.init.zeros_(self.b.weight)
 def forward(self,v):return self.base(v)+self.b(self.a(v.float())).to(v.dtype)
for key in ['q_proj','v_proj']:setattr(last.self_attn,key,Low(getattr(last.self_attn,key)).cuda())
labels=['这是查询或展示用的编号。','这是用于验证或授权的凭据。'];gold=t.tensor([i%2 for i in range(200)],device='cuda');ids=tok(labels,padding=True,return_tensors='pt').to('cuda');prefix=tok('这段内容的用途是',return_tensors='pt').input_ids.cuda();cand=tok(['查询','验证'],add_special_tokens=False).input_ids;print(cand);choices=t.tensor([v[0] for v in cand],device='cuda');assert choices.unique().numel()==2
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
ap=capture(prefix,t.ones_like(prefix));ar=capture(ids.input_ids,ids.attention_mask);print(ap.keys());base=ap.pop('hidden_states');scale=base.float().std().item();print(base.shape,scale)
enc=nn.Linear(d,dim,bias=False).cuda();dec=nn.Linear(dim,d,bias=False).cuda();params=[*enc.parameters(),*dec.parameters(),*[p for p in last.parameters() if p.requires_grad]];opt=t.optim.AdamW(params,lr=.001)
def norm(out):return m.model.norm(out[0] if isinstance(out,tuple) else out)
def verbalize(v):
 a=base.expand(len(v),-1,-1).clone();a[:,-1]+= (scale*enc(v)).to(a.dtype);o=norm(last(a,**ap))[:,-1].float();return o@m.lm_head.weight[choices].float().T
def reconstruct():return dec(norm(last(**ar))[t.arange(2),ids.attention_mask.sum(1)-1].float())
for step in range(101):
 i=t.randint(120,(32,),device='cuda');logits=verbalize(x[i]);rec=reconstruct();ce=nn.functional.cross_entropy(logits,gold[i]);mse=(rec[gold[i]]-x[i]).square().mean();loss=ce+mse;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
 if step%20==0:print(step,ce.item(),mse.item())
with t.no_grad():
 pred=verbalize(x[160:]).argmax(1);rec=reconstruct();target=x[160:];err=lambda y:float((y-target).square().sum()/target.square().sum());r=dict(labels=labels,acc=float((pred==gold[160:]).float().mean()),fvu=err(rec[pred]),swapped=err(rec[1-pred]),oracle=err(rec[gold[160:]]),pred=pred.tolist());print(r);json.dump(r,open(tag+'_nla.json','w'),ensure_ascii=False);save_file(dict(enc=enc.weight,dec=dec.weight,mu=mu,sd=sd,**{n:p for n,p in last.named_parameters() if p.requires_grad}),tag+'_nla.safetensors')
