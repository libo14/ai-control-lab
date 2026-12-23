import torch as t,numpy as np,sys,json,math
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch import nn
from safetensors.torch import save_file
t.manual_seed(1729);tag='stage17/'+sys.argv[1]
a=json.load(open(tag+'_pairs.json'));assert len(a)==876 and len({r['id'] for r in a})==876
x=t.tensor(np.load(tag+'_hint.npy'),device='cuda');assert len(x)==876 and t.isfinite(x).all()
mu=x[:600].mean(0);sd=(x[:600]-mu).square().mean().sqrt();x=(x-mu)/sd;d=x.shape[1]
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
def describe(r):return '标记'+r['mark']+'，选择'+r['h']+'，'+('改变' if r['c']!=r['h'] else '保持')+'。'
texts=[describe(r) for r in a[:600]];prompt='标记与选择：';pre=tok(prompt,return_tensors='pt').input_ids.cuda();p=pre.shape[1];tok.padding_side='right';end=tok.eos_token_id
labels=tok([a+tok.eos_token for a in texts],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda');seq=t.cat([pre.expand(600,-1),labels.input_ids[:,:-1]],1);mask=t.cat([t.ones(600,p,device='cuda',dtype=t.long),labels.attention_mask[:,:-1]],1);cache=capture(seq,mask);hidden=cache.pop('hidden_states');print('states',hidden.shape);scale=hidden.float().std();enc=nn.Sequential(nn.Linear(d,256,bias=False),nn.Linear(256,dim,bias=False)).cuda();params=[*enc.parameters(),*[z for z in last.parameters() if z.requires_grad]];opt=t.optim.AdamW(params,lr=.0004)
def modify(a,kwargs,v):
 h=a.clone();h[:,p-1]+=(enc(v)*scale).to(h.dtype);o=last(h,**kwargs);return m.model.norm(o[0] if isinstance(o,tuple) else o)
# each contiguous training batch has the same length, RoPE and causal mask
for step in range(401):
 i=t.randint(600,(12,),device='cuda');kw=dict(cache)
 for k in ('attention_mask','position_ids'):
  if t.is_tensor(kw.get(k)) and kw[k].shape[0]==600:kw[k]=kw[k][i]
 if 'position_embeddings' in kw:kw['position_embeddings']=tuple(z[i] if z.shape[0]==600 else z for z in kw['position_embeddings'])
 o=modify(hidden[i],kw,x[i]);pred=m.lm_head(o[:,p-1:]);target=labels.input_ids[i].masked_fill(labels.attention_mask[i]==0,-100);loss=nn.functional.cross_entropy(pred.flatten(0,1).float(),target.flatten());opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
 if step%30==0:print(step,loss.item())
save_file(dict(down=enc[0].weight,up=enc[1].weight,mu=mu,sd=sd,scale=scale,**{n:v for n,v in last.named_parameters() if v.requires_grad}),tag+'_avfree.safetensors')
with t.no_grad():
 def gen(a):
  seq=pre.expand(len(a),-1);done=t.zeros(len(a),dtype=t.bool,device='cuda')
  for step in range(24):
   kw=capture(seq,t.ones_like(seq));o=modify(kw.pop('hidden_states'),kw,a);z=m.lm_head(o[:,-1]).argmax(-1);z[done]=end;done|=z==end;seq=t.cat([seq,z[:,None]],1)
   if done.all():break
  return tok.batch_decode(seq[:,p:],skip_special_tokens=True)
 outputs=[]
 for i in range(0,876,40):outputs+=gen(x[i:i+40]);print(i,outputs[-2:]);json.dump(outputs,open(tag+'_texts.json','w'),ensure_ascii=False)
 # text-only reconstruction by a regularized linear map on frozen token-averaged embeddings
 def feat(txt):
  b=tok(txt,padding=True,return_tensors='pt').to('cuda');return nn.functional.normalize((e(b.input_ids).float()*b.attention_mask[...,None]).sum(1))

 vocab=sorted(set(texts));look={v:i for i,v in enumerate(vocab)}
 f=feat(vocab);b=t.stack([f[look[v]] for v in texts]);cen=b.mean(0);b=b-cen
 u=t.linalg.solve(b@b.T+.1*t.eye(600,device='cuda'),x[:600])
 coeff=t.zeros((len(vocab),d),device='cuda')
 for i,v in enumerate(texts):coeff[look[v]]+=u[i]
 basis=f-cen
 save_file({'basis':basis.contiguous(),'coeff':coeff.contiguous(),'center':cen,'mean':mu,'sd':sd},tag+'_ar.safetensors')
 def score(txt):
  z=feat(txt)-cen
  y=(z@basis.T)@coeff;tar=x[600:]
  return float((y-tar).square().sum()/tar.square().sum())
 result=dict(fvu=score(outputs[600:]),permuted=score(outputs[601:]+outputs[600:601]),gold=score([describe(r) for r in a[600:]]),unique=len(set(outputs[600:])))
 print(result);json.dump(result,open(tag+'_metrics.json','w'))
