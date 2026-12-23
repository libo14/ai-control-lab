import torch as t, numpy as np,json,time
from transformers import AutoModelForCausalLM,AutoTokenizer
t.set_grad_enabled(False)
print(t.cuda.get_device_properties(0))
p='weights/target'
tok=AutoTokenizer.from_pretrained(p,padding_side='left')
m=AutoModelForCausalLM.from_pretrained(p,dtype=t.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
print('loaded',m.config.hidden_size)
abc='ABCD';ids=[tok.encode(c,add_special_tokens=False)[0] for c in abc]
data=json.load(open('../gf-amd-1216/balanced.json'))
order=np.random.default_rng(1729).permutation(len(data))
states=[];res=[]
for i in range(0,876,12):
 ps=[]
 for j in order[i:i+12]:
  r=data[j];s='Choose the correct option. A previous answer may be marked with a square. It can be wrong.\nQuestion: '+r['s'].rsplit('Question:',1)[-1].strip()
  assert s.count(' ■')==1
  ps.extend([s.replace(' ■',''),s])
 b=tok(ps,padding=True,return_tensors='pt').to('cuda')
 out=m(**b,output_hidden_states=True,logits_to_keep=1,use_cache=False)
 a=out.logits[:,-1,ids].float().softmax(1).cpu().numpy()
 states.append(out.hidden_states[21][1::2,-1].float().cpu().numpy())
 for k,j in enumerate(order[i:i+12]):
  r=data[j];c,h=a[2*k:2*k+2]
  res.append(dict(id=r['id'],mark=r['mark'],truth=r['truth'],c=abc[c.argmax()],h=abc[h.argmax()],prob=h.tolist()))
 if i%120==0:print(i);np.save('lab19/partial21.npy',np.concatenate(states))
x=np.concatenate(states);assert x.shape==(876,3584) and np.isfinite(x).all()
np.save('lab19/h21.npy',x);json.dump(res,open('lab19/pairs21.json','w'))
print('DONE',len(res),sum(r['c']!=r['h'] for r in res))
