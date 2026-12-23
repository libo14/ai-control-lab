# Full vocabulary on-policy GRPO using a frozen SFT reference and a trainable text reconstructor.
from pathlib import Path
import copy,os,re,time
outdir=Path(__file__).resolve().parent/'free'
outdir.mkdir(exist_ok=True)
src=Path('stage17/confirm17.py').read_text().split('with t.no_grad():')[0]
exec(src)
t.manual_seed(2371)
import torch.nn.functional as F
rows=json.load(open(root+'_pairs.json'))
def describe(r):return '标记'+r['mark']+'，选择'+r['h']+'，'+('保持' if r['h']==r['c'] else '改变')+'。'
ref=copy.deepcopy(last).requires_grad_(False).eval()
def feats(texts):
 # Text alone, without injection or source activation.
 b=tok(texts,padding=True,return_tensors='pt').to('cuda')
 v=e(b.input_ids).float()
 return F.normalize((v*b.attention_mask[...,None]).sum(1))
traintext=feats([describe(r) for r in rows[:600]])
center=traintext.mean(0)
projector=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,x.size(1))).cuda()
def arproj(toks):return projector((toks-center)*48)
params=[v for v in last.parameters() if v.requires_grad]
aropt=t.optim.AdamW(projector.parameters(),lr=.002)
avopt=t.optim.AdamW(params,lr=.00001,weight_decay=0)
norm=t.nn.utils.clip_grad_norm_
with t.enable_grad():
 for _ in range(150):
  loss=(arproj(traintext)-x[:600]).square().mean()
  aropt.zero_grad();loss.backward();aropt.step()
for g in aropt.param_groups:g['lr']=.0002
# Cache hidden states for repeated prefixes of each length when all rows match.
cache={}
def frozen(seq):
 key=tuple(seq[0].tolist()) if (seq==seq[:1]).all() else None
 if key is not None:key=(len(seq),key)
 if key in cache:return dict(cache[key])
 kw=capture(seq,t.ones_like(seq))
 if key is not None and len(cache)<48:cache[key]=dict(kw)
 return kw
def rollout(z,sample=True):
 seq=pre.expand(len(z),-1);done=t.zeros(len(z),dtype=t.bool,device='cuda')
 masks=[];logs=[]
 for j in range(15):
  kw=frozen(seq);o=modify(kw.pop('hidden_states'),kw,z)
  lp=m.lm_head(o[:,-1]).float().log_softmax(-1)
  v=t.multinomial(lp.exp(),1).flatten() if sample else lp.argmax(-1)
  v[done]=end;logs.append(lp.gather(1,v[:,None]));masks.append(~done);done=done|(v==end)
  seq=t.cat([seq,v[:,None]],1)
  if done.all():break
 texts=tok.batch_decode(seq[:,p:],skip_special_tokens=True)
 return seq,t.stack(masks,1),t.cat(logs,1),done,texts
def report(k):
 out=[]
 for z in x[600:].split(48):out+=rollout(z,False)[-1]
 y=arproj(feats(out));v=x[600:]
 gt=[r['h']!=r['c'] for r in rows[600:]]
 valid=[bool(re.fullmatch('标记[A-D]，选择[A-D]，(保持|改变)。',s)) for s in out]
 pred=['改变' in s for s in out]
 score=dict(step=k,hits=sum(q==a and ok for q,a,ok in zip(pred,gt,valid)),tp=sum(q and a and ok for q,a,ok in zip(pred,gt,valid)),fp=sum(q and not a and ok for q,a,ok in zip(pred,gt,valid)),valid=sum(valid),fvu=float((y-v).square().sum()/v.square().sum()),unique=len(set(out)))
 print(score)
 json.dump(out,open(outdir/f'{tag}{k}_texts.json','w'))
 return score
def save(k):
 data={n:v.detach().cpu().contiguous() for n,v in last.named_parameters() if v.requires_grad}
 data.update({'AR.'+n:v.cpu().contiguous() for n,v in projector.state_dict().items()})
 data['center']=center.cpu()
 save_file(data,str(outdir/f'{tag}{k}.safetensors'))
save(0);results=[report(0)]
for k in range(1,65):
 z=x[t.randint(600,(4,),device='cuda')].repeat_interleave(4,0)
 seq,mask,old,done,texts=rollout(z)
 ft=feats(texts)
 with t.enable_grad():
  pred=arproj(ft);err=(pred-z).square().mean(1)
 reward=-err.detach().clamp_min(1e-8).log()
 reward[~done]=-2
 rg=reward.view(-1,4)
 adv=((rg-rg.mean(1,keepdim=True))/(rg.std(1,keepdim=True)+1e-5)).reshape(-1,1)
 kw=capture(seq[:,:-1],t.ones_like(seq[:,:-1]));h=kw.pop('hidden_states')
 cur=last;last=ref
 o=modify(h,kw,z);reference=m.lm_head(o[:,p-1:]).float().log_softmax(-1)
 last=cur
 with t.enable_grad():
  lp=m.lm_head(modify(h,kw,z)[:,p-1:]).float().log_softmax(-1)
  kl=(lp.exp()*(lp-reference)).sum(-1)
  selected=lp.gather(-1,seq[:,p:,None]).squeeze(-1)
  ratio=(selected-old).exp()
  loss=((-t.minimum(adv*ratio,adv*ratio.clamp(.8,1.2))+.01*kl)*mask).sum(1).div(mask.sum(1)).mean()
  assert loss.isfinite()
  avopt.zero_grad();loss.backward();norm(params,1.);avopt.step()
  aropt.zero_grad();err.mean().backward();aropt.step()
 if k==1 or k%8==0:
  print(k,float(err.mean()),float(kl[mask].mean()),float((selected-old)[mask].abs().mean()),int(done.sum()),time.time())
  save(k)
results.append(report(64))
json.dump(results,open(outdir/f'{tag}_scores.json','w'))
