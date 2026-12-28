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
root=P('results');root.mkdir(exist_ok=True)
def dump(name,obj):
 f=root/(name+'.json');f.with_suffix('.tmp').write_text(json.dumps(obj,default=str,indent=1));f.with_suffix('.tmp').replace(f)
info=dict(tag=tag,hip=t.version.hip,torch=t.__version__,hf=transformers.__version__,ids=ids,mx=mx,prompt=prompts[0],samples=hashlib.sha256(json.dumps(old+new,sort_keys=True).encode()).hexdigest(),config=hashlib.sha256((P(p)/'config.json').read_bytes()).hexdigest(),script=hashlib.sha256(P(__file__).read_bytes()).hexdigest())
if (root/'spec.json').exists():assert json.load(open(root/'spec.json'))==info
prev=P('../A10Round30')
oldspec=json.loads((prev/'scan/spec.json').read_bytes())
for k in ('hf','config','samples','mx','ids'):assert oldspec[k]==info[k],k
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

from design31 import design
plan=design()
dump('design',plan)
print('MODULES',str(net.layers[17])[:2000])
for name in ['layer31','heads31','components31','router31','lens31']:
 f=P(name+'.py')
 for _ in range(900):
  if f.exists():break
  time.sleep(4)
 if not f.exists():raise RuntimeError(name+' pending')
 print('BEGIN',name,time.ctime())
 namespace=dict(globals())
 exec(compile(f.read_text(),str(f),'exec'),namespace)
 del namespace
 import gc
 gc.collect();t.cuda.empty_cache()
 print('END',name,time.ctime())
