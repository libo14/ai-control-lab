# Conditional 32-sentence GRPO pilot. Run from gf-amd-1216.
from pathlib import Path
import copy,os
outdir=Path(__file__).resolve().parent
src=Path('stage17/confirm17.py').read_text().split('with t.no_grad():')[0]
exec(src)
seed=int(os.environ.get('PILOT_SEED','1729'));t.manual_seed(seed)
outdir=outdir/('aux'+str(seed));outdir.mkdir(exist_ok=True)
import torch.nn.functional as F
abc='ABCD'
rows=json.load(open(root+'_pairs.json'))
candidates=['标记'+i+'，选择'+j+'，'+k+'。' for i in abc for j in abc for k in ['保持','改变']]
def target(r):return abc.index(r['mark'])*8+abc.index(r['h'])*2+int(r['c']!=r['h'])
truth=t.tensor([target(r) for r in rows],device='cuda')
lab=tok(candidates,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
assert lab.attention_mask.min()==1
branches=[i for i,c in enumerate(lab.input_ids.T) if len(c.unique())>1]
print('branches',branches,lab.input_ids[0])
assert len(branches)==3
seq=t.cat([pre.expand(32,-1),lab.input_ids[:,:-1]],1)
cache=capture(seq,t.ones_like(seq));frozen=cache.pop('hidden_states')
# Only 16 prefixes are needed, one per pair of mark and choice.
ix=t.arange(0,32,2,device='cuda')
heads=[m.lm_head.weight[lab.input_ids[:,k].unique(sorted=True)].float() for k in branches]
inds=[t.unique(lab.input_ids[:,k],sorted=True,return_inverse=True)[1] for k in branches]
def policy(z):
 i=ix.repeat(len(z));kw=dict(cache)
 for k in kw:
  if t.is_tensor(kw[k]) and kw[k].ndim>0 and kw[k].shape[0]==32:kw[k]=kw[k][i]
 if 'position_embeddings' in kw:kw['position_embeddings']=tuple(q[i] if q.shape[0]==32 else q for q in kw['position_embeddings'])
 o=modify(frozen[i],kw,z.repeat_interleave(16,0))
 scores=0
 for k,w,ind in zip(branches,heads,inds):
  lg=(o[:,p-1+k].float()@w.T).log_softmax(-1).reshape(len(z),16,-1)
  scores=scores+lg[:,t.arange(32,device='cuda')//2,ind]
 return scores.log_softmax(1)
# AR receives only decoder text through frozen contextual embeddings.
text=m.model(**lab,use_cache=False).last_hidden_state.float().mean(1)
text=F.normalize(text-text.mean(0))*12
projector=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,x.size(1))).cuda()
pars=[v for v in last.parameters() if v.requires_grad]
assert len(pars)==4
def all_policy():
 with t.no_grad():return t.cat([policy(b) for b in x.split(12)])
ref=all_policy().detach()
aropt=t.optim.AdamW(projector.parameters(),lr=.002)
avopt=t.optim.AdamW(pars,lr=.00002,weight_decay=0)
t.set_grad_enabled(True)
for step in range(150):
 estimates=projector(text)[truth[:600]]
 mse=(estimates-x[:600]).square().mean()
 aropt.zero_grad();mse.backward();aropt.step()
for g in aropt.param_groups:g['lr']=.0002
@t.no_grad()
def report(logp,step):
 idx=logp[600:].argmax(-1);y=truth[600:];a=x[600:];np.save(outdir/(tag+str(step)+"_pred.npy"),idx.cpu().numpy())
 h=projector(text)[idx]
 return dict(step=step,hits=int(((idx%2)==(y%2)).sum()),tp=int(((idx%2)*(y%2)).sum()),fp=int(((idx%2)*(1-y%2)).sum()),exact=int((idx==y).sum()),unique=len(idx.unique()),fvu=float((h-a).square().sum()/a.square().sum()),kl=float((logp[600:].exp()*(logp[600:]-ref[600:])).sum(1).mean()))
def save(k):
 data={n:v.detach().cpu().contiguous() for n,v in last.named_parameters() if v.requires_grad}
 data.update({'AR.'+n:v.cpu().contiguous() for n,v in projector.state_dict().items()})
 data['text']=text.cpu().contiguous()
 save_file(data,str(outdir/(tag+str(k)+'.safetensors')))
result=[report(ref,0)]
initial=copy.deepcopy(projector.state_dict())
print(result)
prevalence=(truth[:600]%2).float().mean()
for k in range(1,201):
 i=t.randint(600,(8,),device='cuda')
 lp=policy(x[i])
 old=lp.detach();choices=t.multinomial(old.exp(),8,replacement=True)
 pred=projector(text)[choices]
 error=(pred-x[i,None]).square().mean(2)
 reward=-error.detach().clamp_min(1e-8).log()
 # Label supervision used only for this auxiliary control, train indices 0..599.
 gold=truth[i,None]
 pos=gold%2
 weight=.5/t.where(pos.bool(),prevalence,1-prevalence)
 reward+=.5*weight*(choices%2==pos).float()+.25*(choices//8==gold//8).float()+.25*((choices//2)%4==(gold//2)%4).float()
 adv=(reward-reward.mean(1,keepdim=True))/(reward.std(1,keepdim=True)+1e-5)
 for epoch in range(2):
  if epoch:lp=policy(x[i])
  ratio=(lp-old).gather(1,choices).exp()
  kl=(lp.exp()*(lp-ref[i])).sum(1).mean()
  loss=-t.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()+.01*kl
  assert loss.isfinite()
  avopt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(pars,1.);avopt.step()
 aropt.zero_grad();error.mean().backward();aropt.step()
 if k%50==0:
  print(k,float(error.mean()),float(kl))
final=all_policy()
result.append(report(final,200))
save(200)
result.append(report(ref,'initial_av_final_ar'))
projector.load_state_dict(initial)
result.append(report(final,'final_av_initial_ar'))
print(result);json.dump(result,open(outdir/(tag+'_pilot.json'),'w'))
