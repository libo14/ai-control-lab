# Conditional 32-sentence GRPO pilot. Run from gf-amd-1216.
from pathlib import Path
import copy,os
outdir=Path(__file__).resolve().parent
src=Path('stage17/confirm17.py').read_text().split('with t.no_grad():')[0]
exec(src)
seed=int(os.environ.get('PILOT_SEED','1729'));t.manual_seed(seed)
outdir=outdir/str(seed);outdir.mkdir(exist_ok=True)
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

from safetensors.torch import load_file
rootdir=outdir.parent
for label in ['1729','1730','1731','aux1729','aux1730','aux1731']:
 path=rootdir/label
 d=load_file(str(path/f'{tag}200.safetensors'),device='cuda:0')
 for n,z in last.named_parameters():
  if z.requires_grad:z.copy_(d[n])
 projector.load_state_dict({k[3:]:v for k,v in d.items() if k.startswith('AR.')})
 a=t.cat([policy(b).argmax(1) for b in x[600:].split(12)])
 match=int((a.cpu().numpy()==np.load(path/f'{tag}200_pred.npy')).sum())
 r=projector(d['text'])[a];s=x[600:];fvu=float((s-r).square().sum()/s.square().sum())
 original=json.load(open(path/f'{tag}_pilot.json'))[1]['fvu']
 print('CHECK',tag,label,match,fvu,abs(fvu-original))
 assert match==276 and abs(fvu-original)<1e-5
print('RELOADED')