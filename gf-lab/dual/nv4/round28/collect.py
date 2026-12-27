import sys,os,json,time,hashlib,traceback
from pathlib import Path as P
import torch as t,numpy as np,transformers
from transformers import AutoTokenizer
tag=sys.argv[1];assert tag in ('ink','q4','q2')
t.set_grad_enabled(False);t.manual_seed(28)
ink=tag=='ink'
if ink:
 from transformers import Inkling2LoopForConditionalGeneration as Model
 p='/tmp/ink2'
elif tag=='q4':
 from transformers import Qwen4MoeForConditionalGeneration as Model
 p='/tmp/gf-q4'
else:
 from transformers import AutoModelForCausalLM as Model
 p='/mnt/workspace/gf-amd-1216/qwen'
tok=AutoTokenizer.from_pretrained(p+('/tokenizer-compat' if tag=='q4' else ''))
tok.padding_side='left'
if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id or 0
ids=[tok.encode(x,add_special_tokens=False) for x in 'AB']
assert all(len(x)==1 for x in ids)
ids=[i[0] for i in ids]
old=json.load(open('/mnt/workspace/Ink27/cases.json'));new=json.load(open('new28.json'))
assert len(old)==96 and len(new)==576
def template(r):
 s=tok.apply_chat_template([dict(role='user',content=r['ab'])],tokenize=False,add_generation_prompt=True,**({'reasoning_effort':'none'} if ink else {'enable_thinking':False}))
 tail='<|message_model|><|content_text|>'
 return s+tail if ink and not s.endswith(tail) else s
prompts=list(map(template,old+new))
length=np.array([len(tok.encode(s,add_special_tokens=False)) for s in prompts]);mx=int(length.max()+4)
root=P(tag);root.mkdir(exist_ok=True)
def dump(name,obj):
 f=root/(name+'.json');f.with_suffix('.tmp').write_text(json.dumps(obj,default=str,indent=1));f.with_suffix('.tmp').replace(f)
info=dict(tag=tag,hip=t.version.hip,torch=t.__version__,hf=transformers.__version__,ids=ids,mx=mx,prompt=prompts[0],samples=hashlib.sha256(json.dumps(old+new,sort_keys=True).encode()).hexdigest(),config=hashlib.sha256((P(p)/'config.json').read_bytes()).hexdigest(),script=hashlib.sha256(P(__file__).read_bytes()).hexdigest())
if (root/'spec.json').exists():assert json.load(open(root/'spec.json'))==info
dump('spec',info)
print('loading',tag,time.ctime(),mx)
opts={} if tag=='q2' else dict(use_kernels=False,experts_implementation='eager',attn_implementation='eager')
m,loading=Model.from_pretrained(p,dtype=t.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,**opts)
dump('load',loading);assert not any(loading.get(k) for k in ['missing_keys','mismatched_keys','error_msgs'])
m.eval()
net=m.model if tag=='q2' else m.model.language_model
L=len(net.layers); layers=[17] if ink else [L//4,L//2,3*L//4,L-1]
print('ready',L,layers,t.cuda.memory_allocated()/2**30,time.ctime())
dump('layers',dict(layers=layers,dtype=str(next(m.parameters()).dtype),mode=opts))
def save(f,**kw):
 assert all(np.isfinite(v).all() for v in kw.values())
 np.savez(root/'partial.npz',**kw);(root/'partial.npz').replace(f)
def arr(x):return x.detach().float().cpu().numpy()
gate=None
if tag=='q4':
 for n,b in net.layers[L//2].named_modules():
  if n.endswith('.gate') or n.endswith('.router'):
   print('router',n,type(b));gate=b;break
def batch(ix,fixed=True,patch=None,route=False,track=True):
 b=tok([prompts[i] for i in ix],add_special_tokens=False,return_tensors='pt',**(dict(padding='max_length',max_length=mx) if fixed else dict(padding=True))).to('cuda')
 assert np.array_equal(arr(b.attention_mask.sum(1)),length[ix])
 states=[];hooks=[];rt=[]
 def hook(mod,args,out):
  h=out[0] if isinstance(out,tuple) else out
  j=len(states);states.append(h[:,-1].clone())
  if patch and patch[0]==j:
   z=h.clone();z[:,-1]=patch[1](h[:,-1])
   return (z,)+out[1:] if isinstance(out,tuple) else z
 def router(mod,args,out):
  for v in (out if isinstance(out,tuple) else (out,)):
   if t.is_tensor(v) and v.is_floating_point() and v.ndim>=2 and v.shape[-1]>=16 and v.numel()//v.shape[-1]==b.input_ids.numel():
    rt.append(v.reshape(len(ix),-1,v.shape[-1])[:,-1].clone());break
 if track:hooks=[net.layers[i].register_forward_hook(hook) for i in layers]
 if route and gate is not None:hooks.append(gate.register_forward_hook(router))
 try:z=m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids]
 finally:
  for h in hooks:h.remove()
 res=dict(a=arr(z),ix=np.array(ix),length=length[ix])
 if track:
  assert len(states)==(3 if ink else 4),len(states)
  res['x']=arr(t.stack(states,1))
 if rt:res['router']=arr(rt[0])
 return res
a=batch(list(range(8)),track=False)['a'];b=batch(list(range(8)),route=True)
diff=float(abs(a-b['a']).max());route=diff==0 and 'router' in b
dump('parity',dict(delta=diff,route=route));print('parity',diff,route,time.ctime())
if tag=='q4' and not route:
 print('router unavailable',[(k,type(v).__name__) for k,v in net.layers[L//2].named_modules()][:18])
def collect(mode,start,end,step):
 for i in range(start,end,step):
  f=root/f'{mode}{i:04}.npz'
  if f.exists():continue
  ix=list(range(i,i+step))
  if mode=='order':ix=ix[::-1]
  before=time.perf_counter()
  r=batch(ix,mode not in ('dyn','one','rep'),route=route and mode in ('fix','new'))
  save(f,elapsed=time.perf_counter()-before,**r)
  if i%16==0:print(mode,i,time.ctime())
for mode in ['fix','dyn','order','one','rep','single']:
 collect(mode,0,96,8 if mode in ('fix','dyn','order') else 1)
collect('new',96,672,8)
print('baseline done',time.ctime())
def pack(mode):
 with_files=sorted(root.glob(mode+'[0-9]*.npz'))
 data=[]
 for f in with_files:
  with np.load(f) as a:data.append({k:a[k] for k in ['ix','a','x']})
 ix=np.concatenate([r['ix'] for r in data]);assert sorted(ix)==list(range(96))
 return [np.concatenate([r[k] for r in data])[ix.argsort()] for k in ['a','x']]
scores,acts=pack('fix')
stable=np.ones(96,bool)
for mode in ['order','one','dyn','single','rep']:
 s,_=pack(mode);stable&=s.argmax(1)==scores.argmax(1)
print('stable',stable.sum())
perm=np.random.default_rng(28).permutation(24)
donors=np.array([4*((i//4+1)%24)+next(j for j in range(4) if old[4*((i//4+1)%24)+j]['letter']==old[i]['letter'] and old[4*((i//4+1)%24)+j]['reverse']==old[i]['reverse']) for i in range(96)])
for j in range(acts.shape[1]):
 for i in range(0,96,8):
  f=root/f'patch{j}_{i:03}.npz'
  if f.exists():continue
  ix=np.arange(i,i+8)
  dest=[ix,ix^1,ix^2,donors[ix],4*perm[ix//4]+(ix+1)%4]
  zs=[]
  for donor in dest:
   v=t.tensor(acts[donor,j],device='cuda')
   zs.append(batch(ix.tolist(),patch=(j,lambda h:v.to(h.dtype)))['a'])
  save(f,ix=ix,donor=np.stack(dest),a=np.stack(zs),stable=stable[ix])
 print('patched',j,time.ctime())
print('DONE',time.ctime())
