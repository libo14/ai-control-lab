import torch.nn as nn
t.manual_seed(33)
tr=np.arange(1024)
def features(tag):
 d=D[tag]
 return np.stack((R,C,Y,d['a'].argmax(1),d['a'].argmax(1)!=Y,[q['depth']<=2 for q in new]),1).astype(int)
old=pr['labels'][:1024][:,[2,1,0,4,3,5]]
fields=[['allowed','denied'],['allow-A','allow-B'],['target-A','target-B'],['chose-A','chose-B'],['right','wrong'],['long','short']]
def describe(a,i):
 words=[q[j] for q,j in zip(fields,a)]
 return (['request','case'][i%2]+' '+' '.join(words)+' .').split()
sentences=[describe(a,i) for i,a in enumerate(old)]
vocab=['<s>','</s>']+sorted(set(sum(sentences,[])))
def ids33(lines):return t.tensor([[0]+[vocab.index(w) for w in line]+[1] for line in lines],device='cuda')
texts=ids33(sentences)
dump('train_text',sentences);log(13,count=len(sentences),unique=len(set(map(tuple,sentences))),fields=fields)
def tensor(x):return t.as_tensor(x,device='cuda',dtype=t.float32)
X0=tensor(np.concatenate([np.load('../AMD32/stable/b%04d.npz'%i)['x'][:,sites] for i in range(0,1024,64)]))
assert X0.abs().max()<1e5
mu=X0.mean(0);sd=X0.std(0).clamp_min(1e-4)
Z=((X0-mu)/sd).clamp(-6,6)
class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.e=nn.Embedding(len(vocab),48);self.r=nn.GRU(48,96,batch_first=True)
  self.out=nn.Linear(96,len(vocab));self.init=nn.Linear(6,96)
  self.adapter=nn.Sequential(nn.Linear(2304,48),nn.ReLU(),nn.Linear(48,96))
  self.lo=nn.Sequential(nn.Linear(96,8,bias=False),nn.Linear(8,len(vocab),bias=False))
  nn.init.zeros_(self.lo[1].weight)
 def forward(self,ids,h,adapt):
  v,_=self.r(self.e(ids),h.unsqueeze(0))
  return self.out(v)+(self.lo(v) if adapt else 0)
 def generate(self,z):
  h=self.adapter(z);seq=t.zeros((len(z),1),device='cuda',dtype=t.long)
  for i in range(12):
   a=self(seq,h,True)[:,-1].argmax(1);seq=t.cat([seq,a[:,None]],1)
  return [' '.join(vocab[i] for i in row).split('</s>')[0].strip() for row in seq[:,1:].tolist()]
def checkpoint33(n,mod,opt,step,**kw):
 t.save(dict(model=mod.state_dict(),optimizer=opt.state_dict(),step=step,rng=t.cuda.get_rng_state(),**kw),root/'saving.pt')
 (root/'saving.pt').replace(root/(n+'.pt'))
av=Decoder().cuda()
with t.enable_grad():
 for phase in (0,1):
  for k,param in av.named_parameters():param.requires_grad_(k.startswith(('adapter','lo'))==bool(phase))
  opt=t.optim.AdamW([p for p in av.parameters() if p.requires_grad],lr=.003)
  for step in range(1,401):
   i=t.randint(1024,(64,),device='cuda')
   h=av.adapter(Z[i,-1]) if phase else av.init(tensor(old)[i])
   logits=av(texts[i,:-1],h,phase)
   loss=F.cross_entropy(logits.flatten(0,1),texts[i,1:].flatten())
   opt.zero_grad();loss.backward();opt.step()
   if step%100==0:checkpoint33('av'+str(phase),av,opt,step,vocab=vocab,mu=mu,sd=sd)
def parse(lines):
 return np.array([[next((i for i,v in enumerate(q) if v in line.split()),-1) for q in fields] for line in lines])
def explain(tag):return av.generate(((tensor(D[tag]['x'][:,sites[-1]])-mu[-1])/sd[-1]).clamp(-6,6))
lines={tag:explain(tag) for tag in D}
dump('generated',lines);bits=parse(lines['AB'])
log(14,accuracy=(bits==features('AB')).mean(0).tolist(),valid=int((bits>=0).all(1).sum()),unique=len(set(lines['AB'])))
def bow(lines):
 return tensor([[int(w in s.split()) for w in vocab] for s in lines])
ar=nn.Sequential(nn.Linear(len(vocab),32),nn.ReLU(),nn.Linear(32,3*2304)).cuda()
inputs=bow([' '.join(s) for s in sentences])
with t.enable_grad():
 opt=t.optim.AdamW(ar.parameters(),lr=.004)
 for step in range(1,301):
  i=t.randint(1024,(64,),device='cuda');loss=F.mse_loss(ar(inputs[i]).view(-1,3,2304),Z[i])
  opt.zero_grad();loss.backward();opt.step()
  if step%100==0:checkpoint33('ar',ar,opt,step,mu=mu,sd=sd,vocab=vocab)
def reconstruct(txt):return ar(bow(txt)).view(-1,3,2304)*sd+mu
rec=reconstruct(lines['AB'])
true=tensor(x)
save(root/'recon.npz',rec=arr(rec),bits=bits)
log(15,cos=arr(F.cosine_similarity(rec,true,dim=2).mean(0)).tolist(),normalized_mse=arr((((rec-true)/sd)**2).mean((0,2))).tolist())
def use(z):return lambda h,i:z[i].to(h[-1].dtype)
log(16,**patch('cycle',[use(rec[:,-1]),use(rec.roll(5,0)[:,-1])]))
def alter(q):
 def change(s):
  a,b=fields[q]
  return ' '.join((b if w==a else a if w==b else w) for w in s.split())
 return reconstruct(list(map(change,lines['AB'])))[:,-1]
log(17,**patch('edit',[use(rec[:,-1]),use(alter(0)),use(alter(1)),use(alter(3))]))
def flips(f):
 a=np.load(root/(f+'.npz'))['a'].argmax(2);return a[:,3:]!=a[:,2:3]
direct=patch('donor',[lambda h,i:h[-1],lambda h,i:h[-1][t.arange(len(i),device='cuda')^1],lambda h,i:h[-1][t.arange(len(i),device='cuda')^2]])
u=flips('edit')[:,:2];v=flips('donor')
log(18,edit_flips=u.sum(0).tolist(),donor_flips=v.sum(0).tolist(),agreement=(u==v).mean(0).tolist(),joint=(u&v).sum(0).tolist(),direct=direct)

