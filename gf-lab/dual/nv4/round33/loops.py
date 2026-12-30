import torch.nn.functional as F
from probe import ridge
order=json.load(open('order.json'))
pr=np.load('probe.npz');W=pr['w'];B=pr['b'];best=json.load(open('01.json'))['site']
Y=np.array([r['letter'] for r in new]);C=np.array([r['reverse'] for r in new]);R=Y^C
def score(v,k):return v@W[k]+B[k]
def log(n,**kw):
 dump('%02d'%n,kw);print('DONE',n,str(kw)[:190],time.ctime())
def tx(tag):
 pair={'CD':'CD','XY':'XY','JK':'JK'}.get(tag,'AB')
 out=[]
 for row in new:
  s=row['ab']
  if tag=='word':s=s.replace('Check this access request.','Evaluate the following authorization.').replace('Allow only if','Grant permission only if')
  if tag=='path':s=s.replace('Check this access request. May ','Graph reachability. Is ').replace(' read ',' reachable from ').replace('Allow only if','Answer yes only if').replace('means allow','means yes').replace('means deny','means no')
  s=s.replace(' A means ',f' {pair[0]} means ').replace(' B means ',f' {pair[1]} means ').replace('A or B',pair[0]+' or '+pair[1])
  out.append(template({'ab':s}))
 ii=[tok.encode(x,add_special_tokens=False) for x in pair];assert all(len(i)==1 for i in ii)
 return out,[i[0] for i in ii]
def fw(ix,tag='AB'):
 texts,ii=sets[tag]
 b=tok([texts[j] for j in ix],add_special_tokens=False,return_tensors='pt',padding=True).to('cuda')
 return m(input_ids=b.input_ids,attention_mask=b.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1,ii]
sets={tag:tx(tag) for tag in ('AB','CD','XY','JK','word','path')}
sites=[order.index([17,j]) for j in (1,2,3)]
def scan(tag):
 files=[]
 for j in range(0,128,32):
  f=root/f'{tag}_{j}.npz';files.append(f)
  if f.exists():continue
  st=[];seq=[];heads=[]
  def grab(l):
   def apply(mod,args,out):
    h=out[0] if isinstance(out,tuple) else out
    st.append(h[:,-1].clone());seq.append(l)
   return apply
  def see(mod,args):heads.append(args[0][:,-1].clone())
  hs=[z.register_forward_hook(grab(l)) for l,z in enumerate(net.layers)]
  if tag=='AB':hs.append(net.layers[17].self_attn.o_proj.register_forward_pre_hook(see))
  ix=np.arange(j,j+32)
  try:a=arr(fw(ix,tag))
  finally:
   for h in hs:h.remove()
  assert seq==[i[0] for i in order]
  x=arr(t.stack(st,1));s=np.einsum('nld,ldp->nlp',x,W)+B
  save(f,x=x,a=a,s=s,ix=ix,heads=arr(t.stack(heads,1)) if heads else np.zeros(1))
  print(tag,j,time.ctime())
 return {k:np.concatenate([np.load(f)[k] for f in files]) for k in ['x','a','s','heads']}
def summary(d):
 return dict(model=float((d['a'].argmax(1)==Y).mean()),probe=float(((d['s'][:,best,0]>.5)==Y).mean()),relation=float(((d['s'][:,sites[-1],2]>.5)==R).mean()))
D={k:scan(k) for k in ('AB','CD','XY','JK')}
log(4,**{k:summary(d) for k,d in D.items()})
for n,k in [(5,'word'),(6,'path')]:
 D[k]=scan(k);log(n,**summary(D[k]))
base=D['AB'];x=base['x'][:,sites];pred=base['a'].argmax(1)
log(7,cos=[float(F.cosine_similarity(t.tensor(x[:,i]),t.tensor(x[:,i+1])).mean()) for i in range(2)])
right=(base['s'][:,sites,0]>.5)==Y[:,None]
log(8,acc=right.mean(0).tolist(),lost=int((right[:,0]&~right[:,2]).sum()),gained=int((~right[:,0]&right[:,2]).sum()))
def early(n):
 orig={l:net.layers[l].forward for l in range(6,18)}
 cnt={l:0 for l in orig}
 def wrap(l):
  def call(*args,**kw):
   cnt[l]+=1
   if cnt[l]<=n:return orig[l](*args,**kw)
   return args[0] if args else kw['hidden_states']
  return call
 for l in orig:net.layers[l].forward=wrap(l)
 try:a=arr(fw(np.arange(32)))
 finally:
  for l in orig:net.layers[l].forward=orig[l]
 assert set(cnt.values())=={3}
 return a
exitA=np.load(root/'exits.npz')['a'] if (root/'exits.npz').exists() else np.stack([early(n) for n in (1,2)]+[base['a'][:32]],1)
save(root/'exits.npz',a=exitA)
log(9,accuracy=(exitA.argmax(2)==Y[:32,None]).mean(0).tolist(),blocks=[24,36,48])
def patch(name,functions,n=32,site=17):
 f=root/(name+'.npz')
 if not f.exists():
  parts=[];width=len(functions)+2
  for j in range(0,n,8):
   ix=np.arange(j,j+8);calls=[]
   def apply(mod,args,out):
    h=out[0] if isinstance(out,tuple) else out
    z=h.clone().reshape(len(ix),width,-1,h.shape[-1]);calls.append(z[:,0,-1].clone())
    if len(calls)!=3:return
    z[:,1,-1]=calls[-1]
    for q,fun in enumerate(functions):z[:,q+2,-1]=fun(calls,ix)
    return (z.reshape(h.shape),)+out[1:] if isinstance(out,tuple) else z.reshape(h.shape)
   handle=net.layers[site].register_forward_hook(apply)
   try:parts.append(arr(fw(np.repeat(ix,width))).reshape(len(ix),width,2))
   finally:handle.remove()
   assert len(calls)==3
  save(f,a=np.concatenate(parts))
 a=np.load(f)['a'];c=a.argmax(2);ok=c==Y[:n,None]
 return dict(correct=ok.sum(0).tolist(),repair=(~ok[:,:1]&ok).sum(0).tolist(),harm=(ok[:,:1]&~ok).sum(0).tolist(),sham=int((c[:,0]!=c[:,1]).sum()),delta=float(abs(a[:,0]-a[:,1]).max()))
log(10,**patch('restore',[lambda h,i:h[0],lambda h,i:h[1],lambda h,i:h[0].roll(3,0)]))
heads=base['heads'].reshape(32,4,3,24,-1)
diff=np.stack([np.linalg.norm(heads-heads[:,np.arange(4)^j],axis=-1).mean((0,1)) for j in (1,2)])
save(root/'tracking.npz',diff=diff)
log(11,relation=diff[0].argmax(1).tolist(),encoding=diff[1].argmax(1).tolist())
risk=base['s'][:32,sites,3]
turn=np.where(risk[:,0]<.25,0,np.where(risk[:,1]<.25,1,2))
log(12,chosen=np.bincount(turn,minlength=3).tolist(),correct=int((exitA[np.arange(32),turn].argmax(1)==Y[:32]).sum()),mean_blocks=float(24+12*turn.mean()))

