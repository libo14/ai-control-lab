import json,os,re,time,sys
from pathlib import Path
import torch as t,numpy as np,yaml
from torch.nn.functional import normalize,linear
from safetensors.torch import load_file
from transformers import AutoModel,AutoModelForCausalLM,AutoTokenizer
t.set_grad_enabled(False)
p=Path('nv4')
def setup(tag):
 d=p/tag;source=Path('weights')/tag
 for f in source.iterdir():
  if f.is_file() and not f.name.startswith('.') and not (d/f.name).exists() and f.suffix in ['.json','.txt','.yaml','.jinja','.safetensors']:
   (d/f.name).symlink_to(f.resolve())
 assert all((d/name).exists() for name in json.load(open(d/'model.safetensors.index.json'))['weight_map'].values())
 meta=yaml.safe_load((d/'nla_meta.yaml').read_text())
 assert meta['extraction_layer_index']==20 and meta['d_model']==3584
 tok=AutoTokenizer.from_pretrained(d,local_files_only=True,padding_side='left')
 return d,meta,tok
x=normalize(t.from_numpy(np.load(p/'h21.npy')).cuda())
assert x.shape==(876,3584)
def gen():
 d,meta,tok=setup('av')
 tokens=meta['tokens']
 content=meta['prompt_templates']['av'].format(injection_char=tokens['injection_char'])
 q=tok.apply_chat_template([dict(role='user',content=content)],add_generation_prompt=True,tokenize=False)
 b=tok(q,add_special_tokens=False,return_tensors='pt').to('cuda')
 ids=b.input_ids[0].tolist();pos=ids.index(tokens['injection_token_id'])
 assert ids.count(ids[pos])==1 and ids[pos-1]==tokens['injection_left_neighbor_id'] and ids[pos+1]==tokens['injection_right_neighbor_id']
 m=AutoModelForCausalLM.from_pretrained(d,dtype=t.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
 print('AV ready',len(ids),pos)
 for i in list(range(600,876,4))+list(range(0,600,4)):
  f=p/f'gen{i}.json'
  if f.exists():continue
  v=x[i:min(i+4,600 if i<600 else 876)]
  e=m.get_input_embeddings()(b.input_ids).repeat(len(v),1,1)
  e[:,pos]=(v*meta['extraction']['injection_scale']).to(e)
  t.manual_seed(1729+i)
  out=m.generate(inputs_embeds=e,attention_mask=b.attention_mask.repeat(len(v),1),do_sample=True,temperature=1.,top_p=1.,top_k=0,repetition_penalty=1.,max_new_tokens=180,pad_token_id=tok.pad_token_id)
  items=[]
  for s in tok.batch_decode(out,skip_special_tokens=True):
   hits=re.findall(r'<explanation>(.*?)</explanation>',s,re.S)
   good=len(hits)==1 and bool(hits[0].strip())
   items.append({'valid':good,'text':hits[0].strip() if good else ''})
  print(i,sum(z['valid'] for z in items),len(items),items[0]['text'][:80])
  f.with_suffix('.tmp').write_text(json.dumps(items));f.with_suffix('.tmp').replace(f)
def score():
 d,meta,tok=setup('ar')
 m=AutoModel.from_pretrained(d,dtype=t.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
 assert len(m.layers)==21
 m.norm=t.nn.Identity()
 w=load_file(str(d/'value_head.safetensors'))['weight'].cuda()
 print('AR ready',w.shape)
 for lo,hi in [(600,876),(0,600)]:
  items=[]
  for i in range(lo,hi,4):
   f=p/f'gen{i}.json'
   for _ in range(300):
    if f.exists():break
    time.sleep(2)
   items+=json.loads(f.read_text())
  assert len(items)==hi-lo
  raw=[]
  for i in range(0,len(items),4):
   texts=[meta['prompt_templates']['ar'].format(explanation=z['text']) for z in items[i:i+4]]
   b=tok(texts,return_tensors='pt',padding=True,add_special_tokens=True).to('cuda')
   suffix=meta['tokens']['critic_suffix_ids']
   assert (b.input_ids[:,-len(suffix):]==t.tensor(suffix,device='cuda')).all()
   positions=(b.attention_mask.cumsum(1)-1).clamp_min(0)
   h=m(**b,position_ids=positions,use_cache=False).last_hidden_state[:,-1]
   raw.append(linear(h,w.to(h)).float())
  y=normalize(t.cat(raw));a=x[lo:hi]
  assert t.isfinite(y).all()
  np.save(p/f'recon{lo}.npy',y.cpu().numpy())
  json.dump(items,open(p/f'texts{lo}.json','w'))
  denom=(a-a.mean(0)).square().sum()
  result=dict(n=len(a),valid=sum(z['valid'] for z in items),cos=float((a*y).sum(1).mean()),fve=float(1-(a-y).square().sum()/denom),shift=float(1-(a-y.roll(1,0)).square().sum()/denom))
  print(result);json.dump(result,open(p/f'score{lo}.json','w'))
if sys.argv[1]=='av':gen()
else:score()
print('peak MiB',t.cuda.max_memory_allocated()/1048576)
