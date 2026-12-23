import torch as t,json,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
t.set_grad_enabled(False)
tok=AutoTokenizer.from_pretrained('qwen',padding_side='left')
m=AutoModelForCausalLM.from_pretrained('qwen',dtype=t.bfloat16).cuda().eval()
ids=[tok.encode(k,add_special_tokens=False) for k in ('A','B')]
assert all(len(i)==1 for i in ids)
out=[]
rows=json.load(open('cases.json'))
for task in ['fibs','scruples','privacy']:
 data=sorted([r for r in rows if r['task']==task],key=lambda r:len(r['prompt']))
 for i in range(0,len(data),12):
  chunk=data[i:i+12]
  prompts=[tok.apply_chat_template([{'role':'user','content':r.pop('prompt')}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in chunk]
  b=tok(prompts,padding=True,return_tensors='pt')
  a=m(input_ids=b.input_ids.cuda(),attention_mask=b.attention_mask.cuda(),use_cache=False,logits_to_keep=1).logits[:,-1].float()
  scores=a[:,[v[0] for v in ids]].softmax(-1)[:,1].tolist()
  for r,p,top in zip(chunk,scores,a.argmax(-1).tolist()):
   out.append(dict(**r,p=p,valid=top in [v[0] for v in ids]))
  json.dump(out,open('pilot.json','w'))
  if i%60==0:print(task,i,len(out))
 print(task,len(out))
import zipfile
with zipfile.ZipFile('../GFResult16.zip','w',8) as z:
 for f in ['sparse.py','sparse.json','pilot.py','pilot.json']:z.write(f)
