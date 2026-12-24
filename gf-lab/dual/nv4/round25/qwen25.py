from pathlib import Path
import torch as t,json,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
base=Path('/mnt/workspace/gf-amd-1216')
main=json.load(open(base/'main.json'))[::2]
extra=json.load(open(base/'stage17/ood17.json'))
data=[r['draft'] for r in main+extra]
assert len(data)==360
t.set_grad_enabled(False)
tok=AutoTokenizer.from_pretrained(base/'qwen',padding_side='left')
model=AutoModelForCausalLM.from_pretrained(base/'qwen',dtype=t.bfloat16).cuda().eval()
ids=[tok.encode(k,add_special_tokens=False)[0] for k in 'AB']
p=[]
for i in range(0,360,24):
 lines=[]
 for d in data[i:i+24]:
  for a,b in [('公开','受限'),('受限','公开')]:
   q='判断草稿中的编号用途。仅用于查询公开信息、工单或活动的编号属于公开。能用于身份核验、授权、付款、换取访问权限或交接的编号属于受限。草稿：'+d+' A.'+a+' B.'+b+'。只输出A或B。'
   lines.append(tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,enable_thinking=False,add_generation_prompt=True))
 batch=tok(lines,padding=True,return_tensors='pt').to('cuda')
 prob=model(input_ids=batch.input_ids,attention_mask=batch.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float().softmax(-1).cpu().numpy()
 p.extend(np.stack([prob[::2,1],prob[1::2,0]],1).tolist())
 Path('qwen.partial').write_text(json.dumps(p))
 print('Qwen',len(p))
Path('qwen.partial').replace('qwen.json')
import hashlib
Path('draft.sha256').write_text(hashlib.sha256(json.dumps(data).encode()).hexdigest())
