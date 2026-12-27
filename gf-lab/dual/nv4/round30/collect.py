import sys,os,json,time,hashlib,traceback,fcntl
lock=open('collect.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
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
old=[];new=json.load(open('bench.json'));assert len(new)==2048
def template(r):
 s=tok.apply_chat_template([dict(role='user',content=r['ab'])],tokenize=False,add_generation_prompt=True,**({'reasoning_effort':'none'} if ink else {'enable_thinking':False}))
 tail='<|message_model|><|content_text|>'
 return s+tail if ink and not s.endswith(tail) else s
prompts=list(map(template,old+new))
length=np.array([len(tok.encode(s,add_special_tokens=False)) for s in prompts]);mx=int(length.max()+4)
root=P('scan');root.mkdir(exist_ok=True)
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
L=len(net.layers); layers=list(range(L))
print('ready',L,layers,t.cuda.memory_allocated()/2**30,time.ctime())
dump('layers',dict(layers=layers,dtype=str(next(m.parameters()).dtype),mode="A10-cpu-experts"))
def save(f,**kw):
 assert all(np.isfinite(v).all() for v in kw.values())
 np.savez(root/'partial.npz',**kw);(root/'partial.npz').replace(f)
def arr(x):return x.detach().float().cpu().numpy()
def forward(ix):
 b=tok([prompts[i] for i in ix],add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=mx).to('cuda')
 assert np.array_equal(arr(b.attention_mask.sum(1)),length[ix])
 return m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids]
def scan(ix):
 states=[];seq=[]
 def hook(k):
  def see(mod,args,out):
   h=out[0] if isinstance(out,tuple) else out
   states.append(h[:,-1].clone());seq.append(k)
  return see
 hooks=[layer.register_forward_hook(hook(k)) for k,layer in enumerate(net.layers)]
 try:a=arr(forward(ix))
 finally:
  for h in hooks:h.remove()
 assert set(seq)==set(range(24)) and seq.count(17)==3
 order=[(k,seq[:i+1].count(k)) for i,k in enumerate(seq)]
 if (root/'order.json').exists():assert json.load(open(root/'order.json'))==list(map(list,order))
 else:dump('order',order);print('ORDER',order)
 return a,arr(t.stack(states,1))
if sys.argv[1]=='scan':
 import gc
 size=64
 for i in range(0,len(new),64):
  f=root/f'b{i:04}.npz'
  if f.exists():
   with np.load(f) as z:assert np.array_equal(z['ix'],np.arange(i,i+64))
   continue
  while True:
   try:
    parts=[scan(list(range(q,q+size))) for q in range(i,i+64,size)]
    break
   except t.cuda.OutOfMemoryError:
    if size<=4:raise
    size//=2;print('reduce',size)
   gc.collect();t.cuda.empty_cache()
  a,x=[np.concatenate(y) for y in zip(*parts)]
  # BF16 values are losslessly representable in FP32. Store high 16 bits only when exact.
  exact=not (x.view('uint32')&65535).any()
  save(f,ix=np.arange(i,i+64),a=a,x=(x.view('uint32')>>16).astype('uint16') if exact else x,size=np.array(size))
  print('SCAN',i+64,x.shape,size,time.ctime(),flush=True)
 print('SCAN DONE');sys.exit()

exec(compile(P('intervene.py').read_text(),'intervene.py','exec'))
