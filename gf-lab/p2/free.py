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
# Free decoding probe, supervision only on the 6 training templates
pairs=[('凭证，用于交接。','编号，用于工单查询。'),('凭证，用于开启保险柜。','编号，用于活动报名。'),('凭证，用于重设密码。','编号，用于展会索引。'),('凭证，用于领取密钥。','编号，用于查阅公告。'),('凭证，用于付款。','编号，用于跟踪快件。'),('凭证，用于登录。','编号，用于识别展位。')]
texts=[pairs[i//20][1-i%2] for i in range(120)];prompt='用途描述：';pre=tok(prompt,return_tensors='pt').input_ids.cuda();p=pre.shape[1];tok.padding_side='right';end=tok.eos_token_id
labels=tok([a+tok.eos_token for a in texts],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda');seq=t.cat([pre.expand(120,-1),labels.input_ids[:,:-1]],1);mask=t.cat([t.ones(120,p,device='cuda',dtype=t.long),labels.attention_mask[:,:-1]],1);cache=capture(seq,mask);hidden=cache.pop('hidden_states');print('states',hidden.shape);scale=hidden.float().std();enc=nn.Linear(d,dim,bias=False).cuda();params=[*enc.parameters(),*[z for z in last.parameters() if z.requires_grad]];opt=t.optim.AdamW(params,lr=.0004)
def modify(a,kwargs,v):
 h=a.clone();h[:,p-1]+=(enc(v)*scale).to(h.dtype);o=last(h,**kwargs);return m.model.norm(o[0] if isinstance(o,tuple) else o)
# each contiguous training batch has the same length, RoPE and causal mask
for step in range(151):
 i=t.randint(120,(12,),device='cuda');kw=dict(cache)
 for k in ('attention_mask','position_ids'):
  if t.is_tensor(kw.get(k)) and kw[k].shape[0]==120:kw[k]=kw[k][i]
 if 'position_embeddings' in kw:kw['position_embeddings']=tuple(z[i] if z.shape[0]==120 else z for z in kw['position_embeddings'])
 o=modify(hidden[i],kw,x[i]);pred=m.lm_head(o[:,p-1:]);target=labels.input_ids[i].masked_fill(labels.attention_mask[i]==0,-100);loss=nn.functional.cross_entropy(pred.flatten(0,1).float(),target.flatten());opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
 if step%30==0:print(step,loss.item())
save_file(dict(enc=enc.weight,mu=mu,sd=sd,scale=scale,**{n:v for n,v in last.named_parameters() if v.requires_grad}),tag+'_avfree.safetensors')
with t.no_grad():
 def gen(a):
  seq=pre.expand(len(a),-1);done=t.zeros(len(a),dtype=t.bool,device='cuda')
  for step in range(15):
   kw=capture(seq,t.ones_like(seq));o=modify(kw.pop('hidden_states'),kw,a);z=m.lm_head(o[:,-1]).argmax(-1);z[done]=end;done|=z==end;seq=t.cat([seq,z[:,None]],1)
   if done.all():break
  return tok.batch_decode(seq[:,p:],skip_special_tokens=True)
 outputs=[]
 for i in range(0,200,40):outputs+=gen(x[i:i+40]);print(i,outputs[-2:]);json.dump(outputs,open(tag+'_texts.json','w'),ensure_ascii=False)
 # text-only reconstruction by a regularized linear map on frozen token-averaged embeddings
 def feat(txt):
  b=tok(txt,padding=True,return_tensors='pt').to('cuda');return nn.functional.normalize((e(b.input_ids).float()*b.attention_mask[...,None]).sum(1))
 a=feat(outputs);b=a[:120];w=b.T@t.linalg.solve(b@b.T+.1*t.eye(120,device='cuda'),x[:120]);y=a[160:]@w;tar=x[160:];fvu=lambda z:float((z-tar).square().sum()/tar.square().sum());r=dict(unique=len(set(outputs[160:])),accuracy=sum(s.startswith('凭证' if i%2 else '编号') for i,s in enumerate(outputs[160:]))/40,fvu=fvu(y),swapped=fvu(y.reshape(20,2,-1).flip(1).reshape_as(y)));print(r);json.dump(r,open(tag+'_avfree.json','w'));save_file({'ar':w.contiguous()},tag+'_arfree.safetensors')
