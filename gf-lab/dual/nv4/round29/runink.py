import sys,os,json,time,hashlib,traceback,fcntl
lock=open('ink30.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
from pathlib import Path as P
import torch as t,numpy as np,transformers
from transformers import AutoTokenizer
tag='ink';assert tag in ('ink','q4','q2')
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
root=P('restore_'+tag);root.mkdir(exist_ok=True)
def dump(name,obj):
 f=root/(name+'.json');f.with_suffix('.tmp').write_text(json.dumps(obj,default=str,indent=1));f.with_suffix('.tmp').replace(f)
info=dict(tag=tag,hip=t.version.hip,torch=t.__version__,hf=transformers.__version__,ids=ids,mx=mx,prompt=prompts[0],samples=hashlib.sha256(json.dumps(old+new,sort_keys=True).encode()).hexdigest(),config=hashlib.sha256((P(p)/'config.json').read_bytes()).hexdigest(),script=hashlib.sha256(P(__file__).read_bytes()).hexdigest())
if (root/'spec.json').exists():assert json.load(open(root/'spec.json'))==info
dump('spec',info)
print('loading',tag,time.ctime(),mx)
from pathlib import Path
import threading,resource,tempfile
def usage():
 print("RSS MiB",int(Path('/proc/self/status').read_text().split("VmRSS:")[1].split()[0])//1024,"gpu",round(t.cuda.memory_allocated()/2**30,2),time.ctime())
def watch():
 while True:
  time.sleep(20);usage()
threading.Thread(target=watch,daemon=True).start()
import transformers.core_model_loading as loader
original_set=loader.set_param_for_module
def stream(model,target_name,param_value,loading_info,hf_quantizer):
 if '.experts.' not in target_name or int(target_name.split('.layers.')[1].split('.')[0])<7:
  param_value=param_value.cuda()
 elif param_value.numel()*param_value.element_size()>2**20:
  # Preserve each expert tensor byte-for-byte using reclaimable file-backed pages.
  fd,name=tempfile.mkstemp(prefix="ink27_",dir="/tmp")
  os.close(fd)
  try:
   mapped=t.from_file(name,shared=True,size=param_value.numel(),dtype=param_value.dtype).view(param_value.shape)
   mapped.copy_(param_value)
   param_value=mapped
  finally:os.unlink(name)
 return original_set(model,target_name,param_value,loading_info,hf_quantizer)
loader.set_param_for_module=stream
m,loading=Model.from_pretrained(p,dtype=t.bfloat16,device_map={"":"cpu"},use_kernels=False,experts_implementation="eager",attn_implementation="eager",output_loading_info=True)
loader.set_param_for_module=original_set
dump('load_report',dict(loading));print(loading);usage()
assert not any(loading.get(k) for k in ["missing_keys","mismatched_keys","error_msgs","unexpected_keys"])
m.eval()
for n,a in m.named_parameters():
 if ".experts." not in n or int(n.split(".layers.")[1].split(".")[0])<7:a.data=a.data.cuda()
for a in m.buffers():a.data=a.data.cuda()
print("READY",t.cuda.memory_allocated()/2**30)
net=m.model if tag=='q2' else m.model.language_model
L=len(net.layers); layers=[17] if ink else [L//4,L//2,3*L//4,L-1]
print('ready',L,layers,t.cuda.memory_allocated()/2**30,time.ctime())
dump('layers',dict(layers=layers,dtype=str(next(m.parameters()).dtype),mode="A10-cpu-experts"))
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
from safetensors.torch import load_file
# Test-set rows only. Use the same chat, ordering and padding as in the parent collection.
parent=P('/mnt/workspace/AMD28')/tag
before=json.load(open(parent/'spec.json'))
for k in ('hf','mx','samples','config','ids'):assert before[k]==info[k]
states=np.concatenate([np.load(f)['x'] for f in sorted(parent.glob('new*.npz'))])[-96:]
original=np.concatenate([np.load(f)['a'] for f in sorted(parent.glob('new*.npz'))])[-96:]
truth=np.array([r['letter'] for r in new[-96:]])

for i in range(0,96,8):
 f=root/f'base{i:02}.npz'
 if not f.exists():
  v=batch(list(range(576+i,584+i)))
  save(f,**v);print('base',i,time.ctime())
if sys.argv[1]=='load':sys.exit(0)
local=np.concatenate([np.load(f)['x'] for f in sorted(root.glob('base*.npz'))])
sources={'baseline':None,'identity':local[:,-1],'amd_state':states[:,-1]}
for mode in ['last','multi']:
 w=load_file(parent/f'av{mode}_ar.safetensors')
 for kind in ('generated','perm','empty','gold'):
  z=np.load(parent/f'av{mode}{kind}.npz')['recon'][-96:]
  raw=z*w['sd'].item()+w['mean'].numpy()
  sources[mode+'_'+kind]=raw.reshape(96,-1,states.shape[-1])[:,-1]
print('readouts',states.shape)
import re
train=np.concatenate([np.load(f)['x'][:,-1] for f in sorted(parent.glob('new*.npz'))])[:384]
which=np.concatenate([np.load(f)['a'] for f in sorted(parent.glob('new*.npz'))])[:384].argmax(1)
centers=np.stack([train[which==i].mean(0) for i in [0,1]])
base=sources
sources=dict(base)
for mode in ['last','multi']:
 lines=json.load(open(parent/f'av{mode}_texts.json'))[-96:]
 matches=[re.search('选择([AB])',s) for s in lines]
 if not all(matches):
  print('invalid choice',mode,sum(m is None for m in matches))
 letter=np.array(['AB'.index(m[1]) if m else 0 for m in matches])
 v=base[mode+'_generated']
 sources[mode+'_generated']=v
 valid=np.array([bool(x) for x in matches])[:,None]
 sources[mode+'_center']=np.where(valid,centers[letter],local[:,-1])
 sources[mode+'_opposite']=np.where(valid,centers[1-letter],local[:,-1])

# The comparison unit is a full four-row graph. Never split its donors.
import gc
arms=[f'{k}{j}' for j in range(3) for k in ('sham','relation','code')]
names=list(sources)+arms
dump('design',dict(names=names,controls='same-forward',reference='base is separate fixed 8'))
def multiple(start,n):
 ix=np.repeat(np.arange(576+start,576+start+n),len(names))
 b=tok([prompts[i] for i in ix],add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=mx).to('cuda')
 assert np.array_equal(arr(b.attention_mask.sum(1)),length[ix])
 seen=[]
 def hook(mod,args,out):
  h=out[0] if isinstance(out,tuple) else out
  j=len(seen)
  z=h.clone()
  last=z[:,-1].reshape(n,len(names),-1).clone()
  before=last[:,0].clone()
  seen.append(before)
  for key,off in [('sham',0),('relation',1),('code',2)]:
   last[:,names.index(key+str(j))]=before[t.arange(n,device=h.device)^off]
  if j==2:
   for key,val in sources.items():
    if val is not None:
     last[:,names.index(key)]=before if key=='identity' else t.as_tensor(val[start:start+n],device=h.device,dtype=h.dtype)
  z[:,-1]=last.flatten(0,1)
  return (z,)+out[1:] if isinstance(out,tuple) else z
 handle=net.layers[17].register_forward_hook(hook)
 try:
  scores=arr(m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids]).reshape(n,len(names),2)
 finally:handle.remove()
 assert len(seen)==3
 return scores,arr(t.stack(seen,1))
size=8
for i in range(0,96,8):
 f=root/f'feedback{i:02}.npz'
 if f.exists() and (root/f'loop{i:02}.npz').exists() and (root/f'control{i:02}.npz').exists():continue
 try:
  if size==8:sc,xx=multiple(i,8)
 except t.cuda.OutOfMemoryError:
  print('reduce',time.ctime());size=4
 if size==4:
  gc.collect();t.cuda.empty_cache()
  chunks=[multiple(i+o,4) for o in [0,4]]
  sc,xx=[np.concatenate(v) for v in zip(*chunks)]
 out=dict(zip(names,sc.transpose(1,0,2)))
 save(root/f'control{i:02}.npz',ix=np.arange(i,i+8),x=xx,a=out['baseline'],size=np.array([size]))
 save(root/f'loop{i:02}.npz',**{k:out[k] for k in arms})
 save(f,**{k:out[k] for k in sources})
 print('intervention',i,size,time.ctime(),t.cuda.max_memory_allocated()/2**30,flush=True)
def logp(z):
 z=z.astype('float64')
 return z-np.logaddexp(z[:,:1],z[:,1:])
result={}
def read(k):return np.concatenate([np.load(f)[k] for f in sorted(root.glob('feedback*.npz'))])
base=read('baseline');lp=logp(base)
for k,value in [('previous',original)]+[(k,read(k)) for k in sources]:
 kl=(np.exp(lp)*(lp-logp(value))).sum(1)
 result[k]=dict(correct=int((value.argmax(1)==truth).sum()),flips=int(sum(value.argmax(1)!=base.argmax(1))),kl=float(kl.mean()),maxdiff=float(abs(value-base).max()))
dump('restore',result)
print(result)
