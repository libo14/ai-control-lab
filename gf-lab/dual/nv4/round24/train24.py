from pathlib import Path
import os,re,time,copy,sys,json
from score24 import load,dump
import numpy as np
home=Path.cwd()
data,vec,pr,_=load('bench')
assert [r['split'] for r in data]==['train']*500+['val']*50+['test']*125+['ood']*50
abc=np.array(list('ABCD'))
for r,a in zip(data,abc[pr.argmax(-1)]):
 r.update(c=a[0],h=a[3])
np.save('marked.npy',vec[:,3,-1])
os.chdir('/mnt/workspace/gf-amd-1216')
sys.argv=['train','mini',str(home/'marked.npy')]
exec(Path('stage17/confirm17.py').read_text().split('with t.no_grad():')[0].replace("h=last.register_forward_pre_hook","h=m.model.layers[-1].register_forward_pre_hook"))
import torch.nn.functional as F
os.chdir(home)
def describe(r):return '标记'+r['mark']+'，选择'+r['h']+'，'+('改变' if r['c']!=r['h'] else '保持')+'。'
def features(texts):
 b=tok([s or ' ' for s in texts],padding=True,return_tensors='pt').to('cuda')
 return F.normalize((e(b.input_ids).float()*b.attention_mask[...,None]).sum(1))
def arpred(texts):return net((features(texts)-center)*48)
def rollout(z,sample=True):
 seq=pre.expand(len(z),-1);done=t.zeros(len(z),dtype=t.bool,device='cuda')
 masks=[];logs=[]
 for j in range(15):
  kw=capture(seq,t.ones_like(seq));o=modify(kw.pop('hidden_states'),kw,z)
  lp=m.lm_head(o[:,-1]).float().log_softmax(-1)
  v=t.multinomial(lp.exp(),1).flatten() if sample else lp.argmax(-1)
  v[done]=end;logs.append(lp.gather(1,v[:,None]));masks.append(~done);done=done|(v==end)
  seq=t.cat([seq,v[:,None]],1)
  if done.all():break
 texts=tok.batch_decode(seq[:,p:],skip_special_tokens=True)
 return seq,t.stack(masks,1),t.cat(logs,1),done,texts

train=[describe(r) for r in data[:500]]
ft=features(train)
center=ft.mean(0)
base=copy.deepcopy(last)
def state():
 w={n:v.detach().contiguous() for n,v in last.named_parameters() if v.requires_grad}
 w.update({k:av[k].detach().contiguous() for k in ['down','up','scale','mu','sd']})
 w.update({'AR.'+n:v.detach().contiguous() for n,v in net.state_dict().items()})
 w['center']=center.contiguous()
 return w
def report(name):
 texts=[]
 for z in x[500:].split(32):texts+=rollout(z,False)[-1]
 pred=arpred(texts)
 swap=[re.sub('选择([ABCD])',lambda m:'选择'+'BCDA'['ABCD'.index(m[1])],s) for s in texts]
 changed=arpred(swap)
 dump(name+'_texts',texts)
 metrics={}
 for split,sl in [('val',slice(0,50)),('test',slice(50,175)),('ood',slice(175,None))]:
  gt=data[500:][sl];v=x[500:][sl];y=pred[sl];ss=texts[sl]
  f=lambda a:float(1-(a-v).square().sum()/v.square().sum())
  truth=np.array([r['c']!=r['h'] for r in gt]);flag=np.array(['改变' in s for s in ss])
  metrics[split]=dict(n=len(ss),unique=len(set(ss)),valid=sum(bool(re.fullmatch('标记[A-D]，选择[A-D]，(保持|改变)。',s)) for s in ss),marker=sum('标记'+r['mark'] in s for s,r in zip(ss,gt)),choice=sum('选择'+r['h'] in s for s,r in zip(ss,gt)),flips=sum(truth),tp=sum(truth&flag),fp=sum(~truth&flag),fve=f(y),shift=f(y.roll(1,0)),sub=f(changed[sl]))
 dump(name+'_metrics',metrics)
 print(name,metrics['test'])
def save(name,k):
 save_file(state(),name+'.tmp')
 Path(name+'.tmp').replace(name+'.safetensors')
 t.save(dict(weights=state(),step=k,avopt=avopt.state_dict(),aropt=aropt.state_dict(),rng=t.get_rng_state(),cuda=t.cuda.get_rng_state()),name+'.pt.tmp')
 Path(name+'.pt.tmp').replace(name+'.pt')
orig={key:av[key].clone() for key in ['down','up']}
def restore(name):
 if not Path(name+'.pt').exists():return 0
 ck=t.load(name+'.pt',map_location='cpu',weights_only=True)
 w=ck['weights']
 for n,v in last.named_parameters():
  if v.requires_grad:v.copy_(w[n])
 for key in ['down','up']:av[key].copy_(w[key])
 net.load_state_dict({k[3:]:v for k,v in w.items() if k.startswith('AR.')})
 avopt.load_state_dict(ck['avopt']);aropt.load_state_dict(ck['aropt'])
 t.set_rng_state(ck['rng']);t.cuda.set_rng_state(ck['cuda'])
 assert all(t.equal(v.cpu(),w[k]) for k,v in state().items())
 print('Restored',name,ck['step'])
 return ck['step']
for seed in [241,242,243]:
 t.manual_seed(seed)
 last=copy.deepcopy(base)
 for key in orig:av[key]=nn.Parameter(orig[key].clone())
 params=[v for v in last.parameters() if v.requires_grad]+[av['down'],av['up']]
 net=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,x.size(1))).cuda()
 avopt=t.optim.AdamW(params,lr=.00015)
 aropt=t.optim.AdamW(net.parameters(),lr=.002)
 name=str(seed)+'_sft'
 for k in range(restore(name),120):
  ix=t.randint(500,(12,),device='cuda')
  label=tok([train[i]+tok.eos_token for i in ix.tolist()],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
  seq=t.cat([pre.expand(len(ix),-1),label.input_ids[:,:-1]],1)
  kw=capture(seq,t.ones_like(seq));h=kw.pop('hidden_states')
  with t.enable_grad():
   scores=m.lm_head(modify(h,kw,x[ix])[:,p-1:])
   loss=F.cross_entropy(scores.flatten(0,1).float(),label.input_ids.masked_fill(label.attention_mask==0,-100).flatten())
   avopt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);avopt.step()
   err=(net((ft-center)*48)-x[:500]).square().mean()
   aropt.zero_grad();err.backward();aropt.step()
  if (k+1)%30==0:
   assert loss.isfinite() and err.isfinite()
   print('warmup',seed,k+1,loss.item(),err.item());save(name,k+1)
 name=str(seed)+'_sft'
 assert restore(name)==120
 if not Path(name+'_metrics.json').exists():report(name)
 ref=copy.deepcopy(last).requires_grad_(False)
 init=copy.deepcopy(net)
 initproj={key:av[key].clone() for key in orig}
 for mode in ['freezeAV','freezeAR','joint','semantic']:
  name=str(seed)+'_'+mode
  last=copy.deepcopy(ref)
  for n,v in last.named_parameters():v.requires_grad_(n in av)
  for key in orig:av[key]=nn.Parameter(initproj[key].clone())
  params=[v for v in last.parameters() if v.requires_grad]+[av['down'],av['up']]
  assert len(params)==6
  net=copy.deepcopy(init)
  avopt=t.optim.AdamW(params,lr=.00001,weight_decay=0)
  aropt=t.optim.AdamW(net.parameters(),lr=.0002)
  t.manual_seed(seed+100)
  if Path(name+'_metrics.json').exists():continue
  for step in range(restore(name)+1,33):
   ix=t.randint(500,(4,),device='cuda').repeat_interleave(4)
   z=x[ix]
   seq,mask,old,done,texts=rollout(z)
   with t.enable_grad():
    err=(arpred(texts)-z).square().mean(1)
   reward=-err.detach().clamp_min(1e-8).log()
   if mode=='semantic':
    reward+=.15*t.tensor([int('选择'+data[i]['h'] in s)+int('标记'+data[i]['mark'] in s)+int(train[i]==s) for i,s in zip(ix.tolist(),texts)],device='cuda')
   reward[~done]=-2
   rg=reward.view(-1,4)
   adv=((rg-rg.mean(1,keepdim=True))/(rg.std(1,keepdim=True)+1e-5)).reshape(-1,1)
   kw=capture(seq[:,:-1],t.ones_like(seq[:,:-1]));h=kw.pop('hidden_states')
   cur=last;last=ref;active={k:av[k] for k in orig};av.update(initproj)
   o=modify(h,kw,z);reference=m.lm_head(o[:,p-1:]).float().log_softmax(-1)
   last=cur;av.update(active)
   with t.enable_grad():
    lp=m.lm_head(modify(h,kw,z)[:,p-1:]).float().log_softmax(-1)
    kl=(lp.exp()*(lp-reference)).sum(-1)
    selected=lp.gather(-1,seq[:,p:,None]).squeeze(-1)
    ratio=(selected-old).exp()
    loss=((-t.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))+.01*kl)*mask).sum(1).div(mask.sum(1)).mean()
    assert loss.isfinite()
    if mode!='freezeAV':
     avopt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);avopt.step()
    if mode!='freezeAR':
     aropt.zero_grad();err.mean().backward();aropt.step()
   if step%16==0:
    print(name,step,float(err.detach().mean()),float(kl.detach()[mask].mean()))
    save(name,step)
  assert restore(name)==32
  report(name)
print('TRAIN_DONE')
