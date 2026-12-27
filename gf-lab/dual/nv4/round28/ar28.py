import torch as t,json,numpy as np
from pathlib import Path as P
from safetensors.torch import load_file
from transformers import AutoTokenizer,AutoModelForCausalLM
t.set_grad_enabled(False)
g=P('/mnt/workspace/gf-amd-1216')
tok=AutoTokenizer.from_pretrained(g/'qwen')
e=AutoModelForCausalLM.from_pretrained(g/'qwen',dtype=t.bfloat16).model.embed_tokens.cuda()
report={}
for tag in ['mini','q4']:
 p=str(g/'stage17'/tag)
 w=load_file(p+'_ar.safetensors',device='cuda:0')
 a=json.load(open(p+'_pairs.json'))
 desc=json.load(open(p+'_texts.json'))[600:]
 x=(t.tensor(np.load(p+'_hint.npy'),device='cuda')-w['mean'])/w['sd']
 y=t.tensor([int(r['c']!=r['h']) for r in a],device='cuda').float()
 b=x[:600]; b=b/b.norm(dim=1,keepdim=True)
 bias=y[:600].mean()
 coef=b.T@t.linalg.solve(b@b.T+t.eye(600,device='cuda'),y[:600]-bias)
 def decision(h):return t.nn.functional.normalize(h)@coef+bias>.5
 ref=decision(x[600:])
 report[tag]={}
 for kind,s in [('generated',desc),('shift',desc[1:]+desc[:1]),('empty',['']*len(desc)),('gold',['标记'+r['mark']+'，选择'+r['h']+'，'+('改变' if r['c']!=r['h'] else '保持')+'。' for r in a[600:]])]:
  if kind=='empty':f=t.zeros(len(desc),w['center'].numel(),device='cuda')
  else:
   u=tok(s,padding=True,return_tensors='pt').to('cuda')
   f=t.nn.functional.normalize((e(u.input_ids).float()*u.attention_mask[...,None]).sum(1))
  h=((f-w['center'])@w['basis'].T)@w['coeff']
  assert t.isfinite(h).all()
  report[tag][kind]=[float(t.cosine_similarity(h,x[600:]).mean()),float((ref==decision(h)).float().mean()),float((decision(h)==y[600:]).float().mean()),float((h-x[600:]).square().sum()/x[600:].square().sum())]
  np.savez(tag+kind+'.npz',h=h.cpu().numpy(),pred=decision(h).cpu().numpy(),ref=ref.cpu().numpy())
 print(tag,report[tag]['generated'])
 json.dump(report,open('ar28.json','w'),indent=1)
