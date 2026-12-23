import numpy as np,torch
base=Path("/mnt/workspace/gf-amd-1216")
os.chdir(base)
tag="mini"
layer=m.model.language_model.layers[12]
code=Path("stage17/mini17.py").read_text()
tt=t
t=tok
exec("abc="+code.split("abc=",1)[1].split("def collect")[0])
t=tt
os.chdir(Path(__file__).resolve().parent)
old=json.load(open(base/"stage17/mini_pairs.json"))
ix=order[600:]
assert all(d[k]["id"]==old[i+600]["id"] for i,k in enumerate(ix))
tok.padding_side="left"
def batch(ps):
 b=tok(ps,padding=True,return_tensors="pt").to("cuda")
 out=[]
 def grab(mod,args):out.append(args[0][:,-1].detach().float().clone())
 h=layer.register_forward_pre_hook(grab)
 try:y=m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
 finally:h.remove()
 a=t.stack(out,1)
 assert a.shape==(len(ps),3,2304) and t.isfinite(a).all() and t.isfinite(y).all()
 return a.cpu().numpy(),y.softmax(-1).cpu().numpy(),b.attention_mask.sum(1).cpu().numpy()
def runpairs(name,pairs,bs):
 for i in range(0,len(pairs),bs):
  f=Path(f"{name}{i:03}.npz")
  if f.exists():continue
  ps=sum(pairs[i:i+bs],[])
  a,y,l=batch(ps)
  if i==0:
   u,v,_=batch(ps[:1])
   print("audit",name,np.max(abs(u-a[:1])),np.max(abs(v-y[:1])),v.argmax(),y[0].argmax())
  np.savez("part.npz",a=a,y=y,l=l)
  Path("part.npz").replace(f)
  print(name,i,len(ps),l.max(),round(t.cuda.max_memory_allocated()/2**30,2),time.ctime())
pairs=[pair(d[k]) for k in ix]
runpairs("hint",pairs,8)
print("HINTDONE")
