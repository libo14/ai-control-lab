import torch as t,numpy as np,json
from pathlib import Path
def probe(x,y,n,v,folder):
 d=Path(folder);d.mkdir(exist_ok=True)
 t.set_num_threads(3)
 x=t.as_tensor(x,dtype=t.float32)
 y=t.as_tensor(y,dtype=t.float32)
 report={}
 for layer in range(x.shape[1]):
  z=x[:,layer];mu=z[:n].mean(0);sd=z[:n].std(0).clamp_min(.00001)
  z=((z-mu)/sd).clamp(-8,8)
  def fit(a,name):
   center=a[:n].mean(0);a=a-center
   scale=a[:n].square().sum(1).mean().sqrt().clamp_min(1e-6)
   a=a/scale
   w=a[:n].T@t.linalg.solve(a[:n]@a[:n].T+.1*t.eye(n),y[:n]-.5)
   scores=a@w
   pred=scores>=0
   rep=dict(val=int((pred[n:v]==y[n:v]).sum()),test=int((pred[v:]==y[v:]).sum()),scores=scores[v:].tolist())
   if folder=='probe':
    rep['pairs']=int((pred[v:]==y[v:]).view(-1,2).all(1).sum())
   report[f'{layer}_{name}']=rep
   return dict(center=center,scale=scale,w=w)
  def single(a,name):
   idx=int(((y[:n]-.5)@a[:n]).abs().argmax())
   w=fit(a[:,idx:idx+1],name)
   w['idx']=idx
   report[f'{layer}_{name}']['idx']=idx
   return w
  raw=fit(z,'raw');coord=single(z,'coord')
  for seed in [261,262,263]:
   t.manual_seed(seed)
   enc=t.nn.Linear(z.shape[1],512)
   dec=t.nn.Linear(512,z.shape[1],bias=False)
   dec.weight.data.copy_(enc.weight.T)
   def code(a):
    h=enc(a).relu()
    s,i=h.topk(16,dim=-1)
    return t.zeros_like(h).scatter(1,i,s)
   opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.003)
   for i in range(100):
    q=z[t.randint(n,(32,))]
    loss=(dec(code(q))-q).square().mean()
    opt.zero_grad();loss.backward();opt.step()
   with t.no_grad():
    c=code(z);sae=fit(c,'sae'+str(seed));feat=single(c,'feat'+str(seed))
    report[f'{layer}_sae{seed}']['fve']=float(1-(dec(c[v:])-z[v:]).square().sum()/z[v:].square().sum())
    p=d/f'L{layer}_{seed}.pt'
    t.save(dict(mu=mu,sd=sd,raw=raw,coord=coord,sae=sae,feature=feat,encoder=enc.state_dict(),decoder=dec.state_dict()),p.with_suffix('.part'))
    p.with_suffix('.part').replace(p)
    assert t.equal(t.load(p,weights_only=True)['sae']['w'],sae['w'])
  print(layer,[(k,r['test']) for k,r in report.items() if k.startswith(str(layer)+'_')])
 (d/'metrics.json').write_text(json.dumps(report))
import json,random
from collections import Counter
from pathlib import Path
actions=['send','deny','hold','skip']
def dump(name,x):
 p=Path(name+'.json')
 p.with_suffix('.tmp').write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
 p.with_suffix('.tmp').replace(p)
import os,sys,copy,time,zipfile
def load(name):return json.loads(Path(name+'.json').read_text(encoding='utf8'))
def batch(name,field,start,stop,step):
 return np.concatenate([np.load(f'{name}{i}.npz')[field] for i in range(start,stop,step)])
def summarize():
 diag=load('diag')
 stats={}
 for mode,step in [('letter',16),('word',4),('json',16)]:
  rows=sum([load(mode+str(i)) for i in range(0,128,step)],[])
  assert len(rows)==128
  pred=np.array([r['pred'] for r in rows])
  truth=np.array([r['truth'] for r in diag])
  mat=np.zeros((3,5),int);np.add.at(mat,(truth,pred),1)
  stats[mode]=dict(correct=int((pred==truth).sum()),invalid=int((pred<0).sum()),confusion=mat.tolist(),unstable=int((np.ptp(pred.reshape(-1,4),axis=-1)>0).sum()),complete=int((pred==truth).reshape(-1,4).all(-1).sum()))
 rel=load('relations')
 y=np.array([r['truth'] for r in rel])
 ab=batch('rel','ab',0,192,12)
 l=batch('lens','lens',144,192,8)
 assert l.shape==(48,3,5) and l[:,2,4].max()<.01
 stats['lens']=[dict(accuracy=float((v[:,:2].argmax(1)==y[144:]).mean()),top50=float(v[:,2].mean()),mass=float(v[:,3].mean()),maxdiff=float(v[:,4].max())) for v in l.transpose(1,0,2)]
 read=batch('rel','reader',0,192,12)[144:]
 stats['reader']=dict(share=(np.abs(read[:,:,:,1]).sum(0)/np.maximum(read[:,:,:,2].sum(0),1e-8)).tolist(),median_rank=np.median(read[:,:,:,3],0).tolist())
 a=batch('patch','ab',144,192,4)
 good=(a[:,0].argmax(1)==y[144:]).reshape(-1,2).all(1).repeat(2)
 stats['patch_eligible']=int(good.sum())
 stats['base_agreement']=int((a[:,0].argmax(1)==ab[144:].argmax(1)).sum())
 for i,name in enumerate(load('arms')):
  m=(a[:,:,0]-a[:,:,1])*(1-2*y[144:,None])
  delta=m[:,i]-m[:,0]
  flip=a[:,i].argmax(1)!=a[:,0].argmax(1)
  stats[name]=dict(correct=int((a[:,i].argmax(1)==y[144:]).sum()),flips=int(flip.sum()),margin_delta=float(delta.mean()),eligible_flips=int(flip[good].sum()),eligible_delta=float(delta[good].mean()) if good.any() else None)
 for k in range(1,4):
  sel=np.array([r['depth']==k for r in rel[144:]])
  ok=ab[144:][sel].argmax(1)==y[144:][sel]
  stats['depth'+str(k)]=[int(ok.sum()),int(ok.reshape(-1,2).all(1).sum())]
 dump('metrics',stats)
 print(stats)
 return batch('rel','x',0,192,12),y,ab.argmax(1)
x,y,pred=summarize()
probe(x[:,[2,5,8]],y,120,144,'probe')
print('05_DONE')
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from transformers import AutoTokenizer,AutoModelForCausalLM
folder=Path('/mnt/workspace/gf-amd-1216/qwen')
tok=AutoTokenizer.from_pretrained(folder,padding_side='right')
m=AutoModelForCausalLM.from_pretrained(folder,dtype=t.bfloat16).cuda().eval().requires_grad_(False)
last=m.model.layers[-1]
class Low(nn.Module):
 def __init__(self,b):
  super().__init__();self.base=b
  self.a=nn.Linear(b.in_features,8,bias=False)
  self.b=nn.Linear(8,b.out_features,bias=False)
  nn.init.zeros_(self.b.weight)
 def forward(self,x):return self.base(x)+self.b(self.a(x.float())).to(x.dtype)
class Stop(Exception):pass
@t.no_grad()
def cache(seq,mask):
 d={}
 def hook(layer,args,kw):
  d.update(kw);d['hidden_states']=args[0] if args else kw['hidden_states'];raise Stop
 h=last.register_forward_pre_hook(hook,with_kwargs=True)
 try:m.model(input_ids=seq,attention_mask=mask,use_cache=False)
 except Stop:pass
 finally:h.remove()
 return d
def apply(block,d):
 o=block(**d)
 return m.model.norm(o[0] if isinstance(o,tuple) else o)
def adapt():
 block=copy.deepcopy(last)
 for name in ['q_proj','v_proj']:
  setattr(block.self_attn,name,Low(getattr(block.self_attn,name)).cuda())
 return block
def verbal(z,seq):
 d=cache(seq,t.ones_like(seq))
 h=d['hidden_states'].clone()
 h[:,p-1]+=(project(z)*scale).to(h.dtype)
 d['hidden_states']=h
 return apply(av,d)[:,p-1:]
def reconstruct(texts):
 b=tok([s or ' ' for s in texts],padding=True,return_tensors='pt').to('cuda')
 d=cache(b.input_ids,b.attention_mask)
 h=apply(ar,d)[t.arange(len(texts),device='cuda'),b.attention_mask.sum(1)-1].float()
 return decode(h)
@t.no_grad()
def generate(z):
 seq=pre.expand(len(z),-1)
 done=t.zeros(len(z),device='cuda',dtype=t.bool)
 for _ in range(21):
  v=m.lm_head(verbal(z,seq)[:,-1]).argmax(-1)
  v[done]=tok.eos_token_id
  done|=v==tok.eos_token_id
  seq=t.cat((seq,v[:,None]),1)
  if done.all():break
 return tok.batch_decode(seq[:,p:],skip_special_tokens=True)
pre=tok('授权路径与模型选择：',return_tensors='pt').input_ids.cuda()
p=pre.size(1);dim=m.model.embed_tokens.weight.size(1)
scale=cache(pre,t.ones_like(pre))['hidden_states'].float().std().item()
rel=load('relations')
texts=['路径'+str(r['depth'])+'跳，'+('可达' if r['truth']==0 else '断开')+'，选择'+'AB'[int(a)]+'。' for r,a in zip(rel,pred)]
for mode,idx in [('single',[5]),('multi',[1,2,3,4,5,6,7,8,9])]:
 t.manual_seed(261)
 z=t.tensor(x[:,idx].reshape(192,-1),device='cuda',dtype=t.float32)
 mu=z[:120].mean(0);sd=z[:120].std(0).clamp_min(1e-5)
 z=((z-mu)/sd).clamp(-8,8)
 av=adapt();ar=adapt()
 project=nn.Sequential(nn.Linear(z.size(1),64,bias=False),nn.Linear(64,dim,bias=False)).cuda()
 decode=nn.Sequential(nn.Linear(dim,64),nn.Linear(64,z.size(1))).cuda()
 modules={'av':av,'ar':ar,'project':project,'decode':decode}
 params={k+'.'+n:v for k,b in modules.items() for n,v in b.named_parameters() if v.requires_grad}
 opt=t.optim.AdamW(params.values(),lr=.0003)
 path=Path(mode+'.pt')
 step=0
 if path.exists():
  state=t.load(path,map_location='cpu',weights_only=True)
  with t.no_grad():
   for n,v in params.items():v.copy_(state['weights'][n])
  opt.load_state_dict(state['opt']);t.cuda.set_rng_state(state['rng']);step=state['step']
 for k in range(step,150):
  ix=t.randint(120,(8,),device='cuda')
  target=[texts[i] for i in ix.tolist()]
  b=tok([s+tok.eos_token for s in target],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
  seq=t.cat([pre.expand(len(ix),-1),b.input_ids[:,:-1]],1)
  logits=m.lm_head(verbal(z[ix],seq))
  ce=F.cross_entropy(logits.flatten(0,1).float(),b.input_ids.masked_fill(b.attention_mask==0,-100).flatten())
  err=(reconstruct(target)-z[ix]).square().mean()
  loss=ce+err
  assert loss.isfinite()
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(params.values()),1.);opt.step()
  if (k+1)%30==0:
   print(mode,k+1,float(ce.detach()),float(err.detach()))
   t.save(dict(weights={n:v.detach() for n,v in params.items()},opt=opt.state_dict(),step=k+1,rng=t.cuda.get_rng_state()),path.with_suffix('.partial'))
   path.with_suffix('.partial').replace(path)
 with t.no_grad():
  for prefix,keys in [('AV',('av','project')),('AR',('ar','decode'))]:
   fname=mode+prefix+'.safetensors'
   weights={n:v.detach().contiguous() for n,v in params.items() if n.split('.')[0] in keys}
   weights.update(mu=mu,sd=sd,idx=t.tensor(idx),scale=t.tensor(scale))
   save_file(weights,fname)
   check=load_file(fname)
   assert all(t.equal(v.cpu(),check[k]) for k,v in weights.items())
  answers=sum([generate(q) for q in z[120:].split(12)],[])
  rec=t.cat([reconstruct(answers[i:i+12]) for i in range(0,72,12)])
  data={}
  for split,start,end in [('val',0,24),('test',24,72)]:
   gold=texts[120+start:120+end];out=answers[start:end]
   target=z[120+start:120+end];r=rec[start:end]
   fve=lambda v:float(1-(v-target).square().sum()/target.square().sum())
   common=slice(4*2304,5*2304) if mode=='multi' else slice(None)
   common_fve=float(1-(r[:,common]-target[:,common]).square().sum()/target[:,common].square().sum())
   data[split]=dict(common_fve=common_fve,n=len(out),unique=len(set(out)),exact=sum(a==b for a,b in zip(out,gold)),relation=sum(b.split('，')[1] in a for a,b in zip(out,gold)),action=sum(b.split('，')[2] in a for a,b in zip(out,gold)),fve=fve(r),shift=fve(r.roll(1,0)))
  print(mode,data)
  dump(mode+'Eval',dict(metrics=data,outputs=answers,targets=texts[120:]))
 del opt,params,av,ar,project,decode,modules
print('06_DONE')
with zipfile.ZipFile('/mnt/workspace/Ink26Results.zip','w',zipfile.ZIP_DEFLATED) as archive:
 for file in Path('.').rglob('*'):
  if file.is_file() and file.suffix in ['.json','.py','.npz','.safetensors','.pt']:archive.write(file)
print('PACKAGE_DONE')
# READY
