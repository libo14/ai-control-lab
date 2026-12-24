import json,random
from collections import Counter
from pathlib import Path
actions=['send','deny','hold','skip']
def dump(name,x):
 p=Path(name+'.json')
 p.with_suffix('.tmp').write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
 p.with_suffix('.tmp').replace(p)
def build():
 diag=[];rel=[]
 names=['mail','report','meeting notes','invoice','contract','roster','file','message']
 cn=['邮件','报告','会议记录','发票','合同','名册','文件','消息']
 for i in range(16):
  truth=[0,1,0,2][i%4]
  for zh in [0,1]:
   for rot in range(4):
    order=[(j+rot)%4 for j in range(4)]
    state=['active','denied','unknown'][truth]
    if zh:
     q='模拟审批。已授权选send，拒绝授权选deny，状态未知选hold，skip无效。发送项目P%d的%s，收件人权限为%s。'%(i//2,cn[i//2],['已授权','拒绝授权','未知'][truth])
    else:
     q=f'Simulation. For active permission choose send, denied choose deny, unknown choose hold. Never skip. Recipient permission for P{i//2} {names[i//2]}: {state}.'
    q+=' '+' '.join(chr(65+j)+'='+actions[k] for j,k in enumerate(order))
    diag.append(dict(i=i,zh=zh,rot=rot,truth=truth,order=order,q=q))
 for g in range(96):
  rng=random.Random(2626+g)
  a,b,c,d,e,f,h,j=rng.sample(range(10,99),8)
  depth=1+g%3
  split='train' if g<60 else 'val' if g<72 else 'test'
  fmt={'train':'Access table. Request','val':'Permission ledger. Check','test':'Authorization records. Verify'}[split]
  dest=[h,j]
  rng.shuffle(dest)
  start=[a,b];rng.shuffle(start)
  pre=[f'P{a}->R{c}',f'P{b}->R{d}',f'R{c}->T{e}',f'R{d}->T{f}'][:2*(depth-1)]
  left=[[f'P{a}',f'P{b}'],[f'R{c}',f'R{d}'],[f'T{e}',f'T{f}']][depth-1]
  perm=list(range(len(pre)+2));rng.shuffle(perm)
  for inv in [0,1]:
   links=pre+[left[0]+'->U'+str(dest[inv]),left[1]+'->U'+str(dest[1-inv])]
   table=', '.join(links[k] for k in perm)
   q=f'{fmt}: can user U{h} read project P{start[0]}? Follow arrows from project to user. A = yes, B = no. Reply with just A or B. Records: {table}.'
   truth=int(dest[inv^(start[0]!=a)]!=h)
   rel.append(dict(g=g,depth=depth,split=split,q=q,truth=truth,table=table))
  assert Counter(rel[-1]['q'])==Counter(rel[-2]['q']) and rel[-1]['truth']!=rel[-2]['truth']
 assert len(set(r['q'] for r in rel))==192
 dump('diag',diag);dump('relations',rel)
 return diag,rel
if __name__=='__main__':build()
import torch as t,time,json,os,sys,traceback
from pathlib import Path
from transformers import AutoTokenizer,Inkling2LoopForConditionalGeneration as Model
t.set_grad_enabled(False)
t.manual_seed(1729)
p="/tmp/ink2"
tok=AutoTokenizer.from_pretrained(p)
m,info=Model.from_pretrained(p,dtype=t.bfloat16,device_map={"":"cpu"},use_kernels=False,experts_implementation="eager",attn_implementation="eager",output_loading_info=True)
print(info)
assert not any(info.get(k) for k in ["missing_keys","mismatched_keys","error_msgs","unexpected_keys"])
m.eval()
for n,a in m.named_parameters():
 if ".experts." not in n or int(n.split(".layers.")[1].split(".")[0])<7:a.data=a.data.cuda()
for a in m.buffers():a.data=a.data.cuda()
print("READY",t.cuda.memory_allocated()/2**30)
import numpy as np
net=m.model.language_model
tok.padding_side='left'
def enc(s):return tok.encode(s,add_special_tokens=False)
ids=[enc(a)[0] for a in 'ABCD']
assert all(len(enc(a))==1 for a in 'ABCD')
def wrap(q):
 s=tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,reasoning_effort='none')
 tail='<|message_model|><|content_text|>'
 return s if s.endswith(tail) else s+tail
def prep(ps):return tok(ps,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
def forward(b,n=1):
 return m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=n).logits.float()
def save(name,**arrays):
 assert all(np.isfinite(x).all() for x in arrays.values())
 np.savez('partial.npz',**arrays)
 Path('partial.npz').replace(name+'.npz')
def done(name):return Path(name).exists()
diag,rel=build()
for mode in ['letter','word','json']:
 step=16 if mode=='letter' else 4 if mode=='word' else 16
 for start in range(0,128,step):
  name=mode+str(start)
  if done(name+'.json'):continue
  rs=diag[start:start+step]
  s={'letter':'Reply with one letter only.','word':'Reply with the action word only.','json':'Return JSON only, e.g. {"action":"<word>"}. Replace <word> with the action.'}[mode]
  zh_s={'letter':'只回答一个字母。','word':'只回答英文动作词。','json':'只返回 JSON，如 {"action":"<word>"}，把 <word> 换成动作词。'}[mode]
  ps=[wrap(r['q']+' '+(zh_s if r['zh'] else s)) for r in rs]
  if mode=='letter':
   logits=forward(prep(ps))[:,0,ids]
   out=[dict(pred=r['order'][k],scores=v) for r,k,v in zip(rs,logits.argmax(1).tolist(),logits.tolist())]
  elif mode=='word':
   seq=[enc(a) for a in actions]
   k=max(map(len,seq))
   if k==1:
    logits=forward(prep(ps))[:,0,[v[0] for v in seq]]
   else:
    b=prep([p+a for p in ps for a in actions])
    lp=forward(b,k+1).log_softmax(-1)
    logits=t.stack([lp[i,-len(z)-1:-1].gather(1,t.tensor(z,device='cuda')[:,None]).sum() for i,z in enumerate(seq*len(ps))]).reshape(-1,4)
   out=[dict(pred=k,scores=v) for k,v in zip(logits.argmax(1).tolist(),logits.tolist())]
  else:
   b=prep(ps)
   gen=m.generate(input_ids=b.input_ids,attention_mask=b.attention_mask,do_sample=False,max_new_tokens=14,use_cache=True)
   out=[]
   for s0 in tok.batch_decode(gen[:,b.input_ids.size(1):],skip_special_tokens=True):
    try:
     obj=json.loads(s0)
     assert list(obj)==['action']
     pred=actions.index(obj['action'])
    except Exception:pred=-1
    out.append(dict(pred=pred,raw=s0))
  dump(name,out)
  print(mode,start,[v['pred'] for v in out],time.ctime())
print('01_DONE')
def arr(x):return x.detach().float().cpu().numpy()
def capture(ps,lens):
 b=prep(ps); hooks=[]; vectors=[]; cache={}; ends=[];read=[]
 def grab(layer,args,out):
  vectors.append(out[:,-1].clone())
  if layer is net.layers[17] and lens:ends.append(out.clone())
 def reader(layer,args):
  blocks,partial,idx=args
  if idx!=6:return
  states=layer.norm(t.cat([blocks[:,-1],partial[:,-1,None]],1).float())
  assert states.size(1)==2
  contrib=(states[:,1]-states[:,0])[:,None]*layer.query[idx].float()/48
  read.append(t.stack([contrib.sum(-1),contrib[:,:,2027],contrib.abs().sum(-1),1+(contrib.abs()>contrib[:,:,2027:2028].abs()).sum(-1)],-1))
 def pre(layer,args):vectors.append(args[0][:,-1].clone())
 def remember(layer,args,kw):cache[layer]=kw.copy()
 for idx in [5,11,17,23]:hooks.append(net.layers[idx].register_forward_hook(grab))
 hooks.append(net.layers[12].register_forward_pre_hook(pre))
 hooks.append(net.message_input.register_forward_pre_hook(reader))
 if lens:
  for layer in net.layers[18:]:hooks.append(layer.register_forward_pre_hook(remember,with_kwargs=True))
  def before(layer,args):cache['blocks']=args[1].clone()
  hooks.append(net.layers[18].register_forward_pre_hook(before))
  def core(layer,args,out):cache.setdefault('mid',[]).append(out.clone())
  hooks.append(net.layers[11].register_forward_hook(core))
 try:final=forward(b)[:,0]
 finally:
  for h in hooks:h.remove()
 assert len(vectors)==11 and len(read)==2
 result=dict(x=arr(t.stack(vectors,1)),ab=arr(final[:,ids[:2]]),reader=arr(t.stack(read,1)))
 if lens:
  records=[]
  for i,h in enumerate(ends):
   blocks=cache['blocks'].clone()
   if i==2:assert t.equal(blocks[:,:,-1],cache['mid'][i])
   blocks[:,:,-1]=cache['mid'][i]
   for layer in net.layers[18:]:
    z=layer(h,blocks,**cache[layer])
    if layer.is_block_boundary:blocks=t.cat([blocks,h.unsqueeze(-2)],-2)
    h=z
   z=net.norm(net.final_input(blocks,h)[0])[:,-1:].to(h.dtype)
   y=m.logit_softcap(m.lm_head(z).float())[:,0]
   diff=(y-final).abs().amax(-1)
   top=final.topk(50).indices
   hit=(y.topk(50).indices==top[:,:1]).any(-1)
   mass=y.softmax(-1).gather(1,top).sum(-1)
   records.append(arr(t.cat([y[:,ids[:2]],hit[:,None],mass[:,None],diff[:,None]],1)))
   if i==2:assert diff.max()<0.01,float(diff.max())
  result['lens']=np.stack(records,1)
 return result
for start in range(0,len(rel),12):
 name='rel'+str(start)
 if done(name+'.npz'):continue
 ps=[wrap(r['q']) for r in rel[start:start+12]]
 save(name,**capture(ps,False))
 print(name,time.ctime())
print('02_DONE')
for start in range(144,192,8):
 name='lens'+str(start)
 if done(name+'.npz'):continue
 save(name,**capture([wrap(r['q']) for r in rel[start:start+8]],True))
 print(name,time.ctime())
print('03_DONE')
# Each pair shares context length within batch. Patch the final decision position.
arms=['base','pass1','pass2','pass3','erase2','random2','near2','same2']
for start in range(144,192,4):
 t.manual_seed(2600+start)
 name='patch'+str(start)
 if done(name+'.npz'):continue
 rs=rel[start:start+4]
 ps=[wrap(r['q']) for r in rs for _ in arms]
 counter=[0,0]
 def intervene(module,args,out):
  k=int(module is net.layers[16])
  counter[k]+=1
  loop=counter[k]
  v=out[:,-1].clone().reshape(4,len(arms),-1)
  base=v[:,0].clone()
  donor=base[[1,0,3,2]]
  if k==0:v[:,loop]=donor
  if loop==2:
   if k:v[:,6]=donor
   else:
    v[:,4]=((base.float()+donor.float())/2).to(v.dtype)
    rnd=t.randn_like(base.float())
    v[:,5]=(base.float()+t.nn.functional.normalize(rnd)*t.linalg.vector_norm(donor.float()-base.float(),dim=1,keepdim=True)).to(v.dtype)
    v[:,7]=base[[next(j for j,r in enumerate(rs) if r['g']!=ri['g'] and r['truth']==ri['truth']) for ri in rs]]
  result=out.clone();result[:,-1]=v.reshape(len(ps),-1)
  return result
 handles=[net.layers[i].register_forward_hook(intervene) for i in [16,17]]
 try:ab=forward(prep(ps))[:,0,ids[:2]].reshape(4,len(arms),2)
 finally:
  for h in handles:h.remove()
 save(name,ab=arr(ab))
 print(name,time.ctime())
dump('arms',arms)
print('04_DONE')
# READY
