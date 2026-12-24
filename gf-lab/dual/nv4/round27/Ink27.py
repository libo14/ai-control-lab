import subprocess as sp,sys,os,time,shutil,traceback,fcntl
from pathlib import Path
script=Path(__file__).resolve()
root=Path('/mnt/workspace')
work=root/'Ink27'
work.mkdir(exist_ok=True)
os.chdir(work)
if '--worker' in sys.argv:
 exec(script.read_text().split('# GPU'+' PAYLOAD\n')[1])
 sys.exit(0)
lock=open('process.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
log=open(root/'Ink27.log','a',buffering=1)
def report(*items):
 print(time.ctime(),*items,file=log,flush=True)
 print(*items,flush=True)
env=dict(os.environ,OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='2',HF_DEACTIVATE_ASYNC_LOAD='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
def run(*args,ink=False):
 report('Run',args[0],args[1:3])
 sp.run(args,check=True,stdout=log,stderr=log,env=dict(env,PYTHONPATH='/tmp/ink26') if ink else env)
for item in ['memory.events','memory.max','memory.current','memory/memory.limit_in_bytes','memory/memory.failcnt']:
 f=Path('/sys/fs/cgroup')/item
 if f.is_file():report(item,f.read_text().strip())
try:
 run('nvidia-smi','--query-gpu=name,memory.free','--format=csv')
 report('free GiB',[(s,shutil.disk_usage(s).free//2**30) for s in ['/tmp',str(root)]])
 f=Path('/tmp/ink26/transformers/models/inkling2_loop/modeling_inkling2_loop.py')
 if not f.exists():
  run(sys.executable,'-m','pip','install','--no-deps','--target','/tmp/ink26','transformers==5.27.1','huggingface_hub==2.8.0','tokenizers==0.23.3','safetensors==0.8.0')
 src=f.read_text()
 for key in ['gate_up_proj','down_proj']:
  term='self.'+key+'[expert_idx]'
  if term+'.to(current_state.device)' not in src: src=src.replace(term,term+'.to(current_state.device)')
 f.write_text(src)
 if not Path('/tmp/ink2/model-00001-of-00001.safetensors').exists():
  run('modelscope','download','--model','thinkingmachines/Inkling-2-Mini','--local_dir','/tmp/ink2')
 shutil.copyfile(script,work/'Ink27.py') if script.parent!=work else None
 run(sys.executable,'-u',str(script),'--worker',ink=True)
 report('ALL DONE')
except Exception:
 traceback.print_exc(file=log);raise
sys.exit(0)
# GPU PAYLOAD
import random,json,re,zipfile,hashlib
from collections import Counter
from pathlib import Path
def dump(n,r):
 p=Path(n+'.json')
 p.with_suffix('.part').write_text(json.dumps(r,ensure_ascii=False,indent=1))
 p.with_suffix('.part').replace(p)
def build():
 rows=[]
 for g in range(24):
  rng=random.Random(27000+g)
  depth=g%3+1
  names=['P','R','T'][:depth]+['U']
  pairs=[rng.sample(range(101,999),2) for k in names]
  left=rng.randrange(2)
  idx=rng.randrange(2)
  pos=list(range(2*depth));rng.shuffle(pos)
  for reverse in [0,1]:
   for sw in [0,1]:
    links=[f'{names[k]}{pairs[k][a]}->{names[k+1]}{pairs[k+1][a^(sw if k==depth-1 else 0)]}' for k in range(depth) for a in range(2)]
    links=[links[j] for j in pos]
    project='P'+str(pairs[0][left]);user='U'+str(pairs[-1][idx])
    edges=dict(z.split('->') for z in links)
    node=project
    for k in range(depth):node=edges[node]
    y=int(node!=user)
    assert y==int((left^sw)!=idx)
    q=f'Access check. May {user} read {project}? Allow only when a directed path goes from the project to that user. Edges: '+', '.join(links)+'. '
    ab=q+['A means allow. B means deny.','A means deny. B means allow.'][reverse]+' Reply with A or B only.'
    rows.append(dict(g=g,depth=depth,y=y,reverse=reverse,letter=y^reverse,q=q,ab=ab))
  assert all(Counter(r['ab'])==Counter(rows[-1]['ab']) for r in rows[-4:])
 assert len({r['ab'] for r in rows})==96
 return rows
arms=['baseline','opposite_relation','recode','both','near','mean','noise','coordinate2008','coordinate2027','sham','same_label']
rows=build()
dump('cases',rows);dump('arms',arms)
import torch as t,time,json,os,sys,traceback
from pathlib import Path
from transformers import AutoTokenizer,Inkling2LoopForConditionalGeneration as Model
t.set_grad_enabled(False)
t.manual_seed(1729)
p="/tmp/ink2"
tok=AutoTokenizer.from_pretrained(p)
# Move parameters to their final device as soon as each tensor is ready.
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
m,info=Model.from_pretrained(p,dtype=t.bfloat16,device_map={"":"cpu"},use_kernels=False,experts_implementation="eager",attn_implementation="eager",output_loading_info=True)
loader.set_param_for_module=original_set
print(info);usage()
assert not any(info.get(k) for k in ["missing_keys","mismatched_keys","error_msgs","unexpected_keys"])
m.eval()
for n,a in m.named_parameters():
 if ".experts." not in n or int(n.split(".layers.")[1].split(".")[0])<7:a.data=a.data.cuda()
for a in m.buffers():a.data=a.data.cuda()
print("READY",t.cuda.memory_allocated()/2**30)
import numpy as np
net=m.model.language_model
tok.padding_side='left'
def enc(s):return tok.encode(s,add_special_tokens=False)
ids=[enc(a)[0] for a in 'ABCD']
assert all(len(enc(a))==1 for a in 'ABCD')
def wrap(q):
 s=tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,reasoning_effort='none')
 tail='<|message_model|><|content_text|>'
 return s if s.endswith(tail) else s+tail
def prep(ps):return tok(ps,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
def forward(b,n=1):
 return m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=n).logits.float()
def save(name,**arrays):
 assert all(np.isfinite(x).all() for x in arrays.values())
 np.savez('partial.npz',**arrays)
 Path('partial.npz').replace(name+'.npz')
def done(name):return Path(name).exists()

def arr(x):return x.detach().float().cpu().numpy()
def clean(ps):
 states=[]
 def grab(layer,args,out):states.append(out[:,-1].clone())
 h=net.layers[17].register_forward_hook(grab)
 try:out=forward(prep(ps))[:,0,ids[:2]]
 finally:h.remove()
 assert len(states)==3
 return arr(out),arr(t.stack(states,1))
for i in range(0,96,8):
 if done(f'base{i}.npz'):continue
 scores,x=clean([wrap(r['ab']) for r in rows[i:i+8]])
 save('base'+str(i),scores=scores,x=x)
 print('baseline',i,time.ctime())
act=np.concatenate([np.load(f'base{i}.npz')['x'] for i in range(0,96,8)])
def intervene(i):
 # Four states per graph. XOR 1 changes relation, XOR 2 changes answer coding.
 t.manual_seed(i+2700)
 ps=[wrap(r['ab']) for r in rows[i:i+4] for _ in arms]
 calls=[0,0];hidden=[]
 def hook(layer,args,out):
  near=int(layer is net.layers[16])
  calls[near]+=1
  if calls[near]!=3:return
  v=out[:,-1].clone().reshape(4,len(arms),-1)
  src=v[:,0].clone()
  opp=src[[1,0,3,2]]
  if near:v[:,4]=opp
  else:
   hidden.append(src)
   v[:,1]=opp
   v[:,2]=src[[2,3,0,1]]
   v[:,3]=src[[3,2,1,0]]
   v[:,5]=((opp.float()+src.float())*.5).to(v.dtype)
   eps=t.nn.functional.normalize(t.randn_like(src.float()))
   v[:,6]=(src.float()+eps*(opp-src).float().norm(dim=1,keepdim=True)).to(v.dtype)
   v[:,7,2008]=opp[:,2008];v[:,8,2027]=opp[:,2027]
   v[:,9]=src
   # Other project, same path depth, true relation and coding.
   ix=[next(j for j,r in enumerate(rows) if r['g']==(a['g']+3)%24 and a['y']==r['y'] and a['reverse']==r['reverse']) for a in rows[i:i+4]]
   v[:,10]=t.tensor(act[ix,-1],device=v.device,dtype=v.dtype)
  changed=out.clone();changed[:,-1]=v.reshape(len(ps),-1)
  return changed
 hs=[net.layers[j].register_forward_hook(hook) for j in [16,17]]
 try:y=forward(prep(ps))[:,0,ids[:2]].reshape(4,len(arms),2)
 finally:
  for h in hs:h.remove()
 assert calls==[3,3]
 return arr(y),arr(hidden[0])
for i in range(0,96,4):
 if done(f'patch{i}.npz'):continue
 y,x=intervene(i)
 save('patch'+str(i),scores=y,x=x)
 print('patch',i,time.ctime())
unique=[r for r in rows if not r['reverse']]
for i in range(0,48,8):
 if done(f'word{i}.npz'):continue
 ps=[wrap(r['q']+'Reply only with allow or deny.') for r in unique[i:i+8]]
 candidates=['allow','deny']
 seq=[enc(a) for a in candidates]
 k=max(map(len,seq))
 b=prep([p+a for p in ps for a in candidates])
 for j,z in enumerate(seq*len(ps)):assert b.input_ids[j,-len(z):].tolist()==z
 lp=forward(b,k+1).log_softmax(-1)
 scores=t.stack([lp[j,-len(z)-1:-1].gather(1,t.tensor(z,device='cuda')[:,None]).sum() for j,z in enumerate(seq*len(ps))]).reshape(-1,2)
 save('word'+str(i),scores=arr(scores))
 print('word',i,time.ctime())
for i in range(0,48,12):
 if done(f'json{i}.json'):continue
 ps=[wrap(r['q']+'Return JSON only with key "action" and value "allow" or "deny".') for r in unique[i:i+12]]
 b=prep(ps)
 out=m.generate(input_ids=b.input_ids,attention_mask=b.attention_mask,do_sample=False,max_new_tokens=16,use_cache=True)
 data=[]
 for s0 in tok.batch_decode(out[:,b.input_ids.size(1):],skip_special_tokens=True):
  try:
   obj=json.loads(s0)
   assert list(obj)==['action']
   pred=['allow','deny'].index(obj['action'])
  except Exception:pred=-1
  data.append(dict(raw=s0,pred=pred))
 dump('json'+str(i),data)
 print('json',i,time.ctime())
with zipfile.ZipFile('/mnt/workspace/Ink27Results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for file in sorted(Path('.').iterdir()):
  if file.suffix in ['.py','.npz','.json']:z.write(file)
print('PACKAGE_DONE',hashlib.sha256(Path('/mnt/workspace/Ink27Results.zip').read_bytes()).hexdigest())

