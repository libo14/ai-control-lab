import torch as t, numpy as np,json,time,transformers
from pathlib import Path as P
from transformers import AutoTokenizer,AutoModelForCausalLM
p='/mnt/workspace/gf-amd-1216/qwen'
tok=AutoTokenizer.from_pretrained(p); tok.padding_side='left'
t.set_grad_enabled(False)
m=AutoModelForCausalLM.from_pretrained(p,dtype=t.bfloat16).cuda().eval()
print(m.config.model_type,transformers.__version__)
ids=[tok.encode(x,add_special_tokens=False) for x in 'AB']
assert all(len(x)==1 for x in ids)
ids=[x[0] for x in ids]
rows=json.load(open('/mnt/workspace/Ink27/cases.json'))
out=[]
for i in range(0,96,8):
 r=rows[i:i+8]
 ps=[tok.apply_chat_template([dict(role='user',content=x['ab'])],add_generation_prompt=True,enable_thinking=False,tokenize=False) for x in r]
 b=tok(ps,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
 z=m(**b,use_cache=False,output_hidden_states=True,logits_to_keep=1)
 a=z.logits[:,-1,ids].float().cpu().numpy()
 h=t.stack([z.hidden_states[j][:,-1] for j in (4,12,-2)],1).float().cpu().numpy()
 assert np.isfinite(a).all() and np.isfinite(h).all()
 out.extend((a.argmax(1)==[x['letter'] for x in r]).tolist())
 np.savez('tmp2.npz',h=h,a=a,length=b.attention_mask.sum(1).cpu().numpy(),ids=ids)
 P('tmp2.npz').replace('q2_%02d.npz'%i)
 print(i+8,sum(out),time.ctime())
print('DONE')
