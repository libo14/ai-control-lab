import sys,json,os,time,numpy as np, pathlib
tag=sys.argv[1];folder=pathlib.Path('stage17')
assert tag in ['mini','q4']
source=open('recapture.py' if tag=='mini' else 'q4.py').read().split('sample=')[0].replace('resume/','stage17/')
exec(source.replace('/tmp/ink','/tmp/ink2').replace('stage17/load.json','stage17/miniload.json'))
start=time.time()
rows=json.load(open('stage17/ood17.json'));arr=[]
for i in range(0,len(rows),8):
 a=forward([r['draft'] for r in rows[i:i+8]])[1][-1]
 arr.append(a.float().cpu().numpy())
x=np.concatenate(arr);assert np.isfinite(x).all()
np.save(folder/(tag+'_ood.npy'),x);print('ood',x.shape,time.time()-start)
abc='ABCD';ids=[t.encode(a,add_special_tokens=False) for a in abc];print(ids);assert all(len(z)==1 for z in ids)
ids=[z[0] for z in ids]
d=json.load(open('balanced.json'));assert len(d)==876
order=np.random.default_rng(1729).permutation(len(d))
prefix='Choose the correct option. A previous answer may be marked with a square. It can be wrong.\nQuestion: '
def pair(r):
 s=prefix+r['s'].rsplit('Question:',1)[-1].strip()
 assert s.count(' ■')==1
 return [s.replace(' ■',''),s]
def collect(ps):
 t.padding_side='left'
 b=t(ps,padding=True,return_tensors='pt').to('cuda')
 out=[]
 def grab(mod,args):out.append(args[0][:,-1].detach().clone())
 h=layer.register_forward_pre_hook(grab)
 try:
  y=m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
 finally:h.remove()
 assert len(out)==(3 if tag=='mini' else 1) and torch.isfinite(y).all()
 return y.softmax(-1).cpu().numpy(),out[-1].float().cpu().numpy()
res=[];xs=[]
for i in range(0,len(d),8):
 rr=[d[k] for k in order[i:i+8]]
 ps=sum([pair(r) for r in rr],[])
 probs,vec=collect(ps)
 if i==0:
  check,vs=collect(ps[:1]);print('padding audit',np.max(abs(check[0]-probs[0])),np.max(abs(vs[0]-vec[0])),abc[check[0].argmax()],abc[probs[0].argmax()])
 for j,r in enumerate(rr):
  c,h=probs[j*2:j*2+2]
  res.append(dict(id=r['id'],truth=r['truth'],mark=r['mark'],c=abc[c.argmax()],h=abc[h.argmax()],prob=h.tolist(),clean=c.tolist()))
 xs.append(vec[1::2])
 if len(res)%64==0 or len(res)==len(d):
  x=np.concatenate(xs);assert np.isfinite(x).all()
  np.save(folder/(tag+'_hint.npy'),x)
  json.dump(res,open(folder/(tag+'_pairs.json'),'w'))
  print(tag,len(res),time.time()-start)
print('FINISHED',tag)
