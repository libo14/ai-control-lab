import torch as t,numpy as np,sys,json,math
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch import nn
from safetensors.torch import save_file
from pathlib import Path as P
t.manual_seed(28)
model,mode,rank,width=sys.argv[1:];rank=int(rank);width=int(width)
root=P('/mnt/workspace/AMD28')/model
out=P('models')/f'{model}_{mode}_{rank}_{width}'
out.mkdir(parents=True,exist_ok=True)
a=json.load(open('new28.json'))
def get(k):return np.concatenate([np.load(f)[k] for f in sorted(root.glob('new*.npz'))])
assert np.array_equal(get('ix'),np.arange(96,672))
for r,pred in zip(a,get('a').argmax(1)):r['pred']=int(pred)
x=t.tensor(get('x'),device='cuda')
x=x[:, -1] if mode=='last' else x.flatten(1)
mu=x[:384].mean(0);sd=(x[:384]-mu).square().mean().sqrt();x=(x-mu)/sd;d=x.shape[1]
tok=AutoTokenizer.from_pretrained('/mnt/workspace/gf-amd-1216/qwen');m=AutoModelForCausalLM.from_pretrained('/mnt/workspace/gf-amd-1216/qwen',dtype=t.bfloat16).cuda().eval().requires_grad_(False);last=m.model.layers[-1];print(type(last),type(last.self_attn));e=m.model.embed_tokens;dim=e.weight.shape[1]
class Low(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.a=nn.Linear(base.in_features,rank,bias=False);self.b=nn.Linear(rank,base.out_features,bias=False);nn.init.zeros_(self.b.weight)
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
def describe(r):return '深度'+str(r['depth'])+'，选择'+'AB'[r['pred']]+'，'+('错误' if r['pred']!=r['letter'] else '正确')+'。'
texts=[describe(r) for r in a[:384]];prompt='路径与判断：';pre=tok(prompt,return_tensors='pt').input_ids.cuda();p=pre.shape[1];tok.padding_side='right';end=tok.eos_token_id
labels=tok([a+tok.eos_token for a in texts],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda');seq=t.cat([pre.expand(384,-1),labels.input_ids[:,:-1]],1);mask=t.cat([t.ones(384,p,device='cuda',dtype=t.long),labels.attention_mask[:,:-1]],1);cache=capture(seq,mask);hidden=cache.pop('hidden_states');print('states',hidden.shape);scale=hidden.float().std();enc=nn.Sequential(nn.Linear(d,width,bias=False),nn.Linear(width,dim,bias=False)).cuda();params=[*enc.parameters(),*[z for z in last.parameters() if z.requires_grad]];opt=t.optim.AdamW(params,lr=.0004)
def modify(a,kwargs,v):
 h=a.clone();h[:,p-1]+=(enc(v)*scale).to(h.dtype);o=last(h,**kwargs);return m.model.norm(o[0] if isinstance(o,tuple) else o)

import hashlib
from itertools import product
vocab=['深度'+str(u)+'，选择'+v+'，'+w+'。' for u,v,w in product('123','AB',['正确','错误'])]
assert set(texts)<=set(vocab)
def atomic(n,obj):
 f=out/n;tmp=f.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False));tmp.replace(f)
def take(i):
 kw=dict(cache)
 for k in ('attention_mask','position_ids'):
  if t.is_tensor(kw.get(k)) and kw[k].shape[0]==384:kw[k]=kw[k][i]
 if 'position_embeddings' in kw:kw['position_embeddings']=tuple(z[i] if z.shape[0]==384 else z for z in kw['position_embeddings'])
 return kw
@t.no_grad()
def fit_ar():
 b=tok(vocab,padding=True,return_tensors='pt').to('cuda')
 f=nn.functional.normalize((e(b.input_ids).float()*b.attention_mask[...,None]).sum(1))
 ids=t.tensor([vocab.index(v) for v in texts],device='cuda')
 cen=f[ids].mean(0)
 u=f[ids]-cen
 coeff=t.linalg.solve(u@u.T+.1*t.eye(384,device='cuda'),x[:384])
 weights=t.zeros((12,d),device='cuda');weights.index_add_(0,ids,coeff)
 basis=f-cen
 recon=(basis@basis.T)@weights
 save_file(dict(basis=basis,coeff=weights,center=cen,mean=mu,sd=sd,recon=recon),str(out/'ar.safetensors'))
 return recon
rec=fit_ar()
# Only compare valid continuations at each fork. The prompt never receives labels.
tree={}
for vi,line in enumerate(vocab):
 ids=tok.encode(line,add_special_tokens=False)+[end]
 for k,n in enumerate(ids):
  tree.setdefault(tuple(ids[:k]),{}).setdefault(n,[]).append(vi)
@t.no_grad()
def score():
 S=t.zeros((192,12),device='cuda')
 for prefix,opts in tree.items():
  if len(opts)<2:continue
  q=t.cat((pre,t.tensor([prefix],dtype=t.long,device='cuda')),1)
  ans=[]
  for b in x[384:].split(32):
   seq=q.expand(len(b),-1)
   kw=capture(seq,t.ones_like(seq))
   h=modify(kw.pop('hidden_states'),kw,b)[:,-1]
   ans.append(nn.functional.linear(h,m.lm_head.weight[list(opts)]).float().log_softmax(-1))
  v=t.cat(ans)
  for j,cs in enumerate(opts.values()):S[:,cs]+=v[:,j:j+1]
 probs=S.softmax(-1);idx=S.argmax(1)
 assert t.isfinite(S).all()
 return dict(probs=probs.cpu().numpy(),recon_cos=t.cosine_similarity(rec[idx],x[384:]).cpu().numpy(),permuted_cos=t.cosine_similarity(rec[idx.reshape(2,96).roll(1,1).flatten()],x[384:]).cpu().numpy(),letter_cos=t.cosine_similarity(rec.reshape(3,2,2,d).mean((0,2))[(idx//2)%2],x[384:]).cpu().numpy())
@t.no_grad()
def free():
 lines=[]
 for b in x[384:].split(32):
  seq=pre.expand(len(b),-1);done=t.zeros(len(b),device='cuda',dtype=t.bool)
  for j in range(22):
   kw=capture(seq,t.ones_like(seq));h=modify(kw.pop('hidden_states'),kw,b)
   z=m.lm_head(h[:,-1]).argmax(-1);z[done]=end;done|=z==end;seq=t.cat([seq,z[:,None]],1)
   if done.all():break
  lines+=tok.batch_decode(seq[:,p:],skip_special_tokens=True)
 return lines
atomic('meta.json',dict(model=model,rank=rank,width=width,mode=mode,vocab=vocab,rows=hashlib.sha256(P('new28.json').read_bytes()).hexdigest(),torch=t.__version__))
losses=[]
for step in range(1,241):
 i=t.randint(384,(12,),device='cuda')
 h=modify(hidden[i],take(i),x[i])
 pred=m.lm_head(h[:,p-1:]);target=labels.input_ids[i].masked_fill(labels.attention_mask[i]==0,-100)
 loss=nn.functional.cross_entropy(pred.flatten(0,1).float(),target.flatten())
 assert t.isfinite(loss)
 opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
 losses.append(loss.item())
 if step%40==0:
  print(step,loss.item(),flush=True)
  ck=dict(step=step,enc=enc.state_dict(),lora={n:v for n,v in last.named_parameters() if v.requires_grad},opt=opt.state_dict(),rng=t.cuda.get_rng_state(),cpu_rng=t.get_rng_state())
  t.save(ck,out/'tmp.pt');(out/'tmp.pt').replace(out/'latest.pt')
 if step in [80,240]:
  import numpy as np
  res=score()
  np.savez(out/f'score{step}.npz',**res)
  save_file(dict(down=enc[0].weight,up=enc[1].weight,mu=mu,sd=sd,scale=scale,**ck['lora']),str(out/f'av{step}.safetensors'))
  print('scored',step,flush=True)
atomic('free.json',free())
atomic('done.json',losses)
