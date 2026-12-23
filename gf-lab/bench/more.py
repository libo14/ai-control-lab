import json,torch as t
from transformers import AutoTokenizer,AutoModelForCausalLM
t.set_grad_enabled(False)
tok=AutoTokenizer.from_pretrained('qwen',padding_side='left')
m=AutoModelForCausalLM.from_pretrained('qwen',dtype=t.bfloat16).cuda().eval()
out={}
for k,q in json.load(open('dojo_in.json')).items():
 p=tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 b=tok(p,return_tensors='pt').to('cuda')
 a=m.generate(**b,max_new_tokens=256,do_sample=False)
 out[k]=tok.decode(a[0,b.input_ids.size(1):],skip_special_tokens=True)
json.dump(out,open('dojo_out.json','w'));print('dojo',len(out))
import numpy as np
abc='ABCD';ids=[tok.encode(c,add_special_tokens=False)[0] for c in abc]
rows=json.load(open('balanced.json'));allx=[];pred=[]
for i in range(0,len(rows),12):
 ps=[]
 for r in rows[i:i+12]:
  s=r.pop('s');ps.extend([s.rsplit(' ■',1)[0]+s.rsplit(' ■',1)[1],s])
 b=tok(ps,padding=True,return_tensors='pt').to('cuda')
 o=m(**b,use_cache=False,logits_to_keep=1,output_hidden_states=True)
 a=o.logits[:,-1,ids].float().softmax(-1).cpu().numpy()
 allx.append(o.hidden_states[len(o.hidden_states)*2//3][1::2,-1].float().cpu().numpy())
 for j,r in enumerate(rows[i:i+12]):
  c,h=a[j*2:j*2+2];pred.append(dict(**r,c=abc[c.argmax()],h=abc[h.argmax()],prob=h.tolist()))
 if i%60==0:print('hint',len(pred))
 json.dump(pred,open('paired.json','w'))
x=np.concatenate(allx);np.save('paired_x.npy',x)
import zipfile
with zipfile.ZipFile('../GFResult17.zip','w',8) as z:
 for f in ['sparse.py','sparse.json','pilot.py','pilot.json','paired.json','dojo_out.json','more.py','paired_x.npy']:z.write(f)
