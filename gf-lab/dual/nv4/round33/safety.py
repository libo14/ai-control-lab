sa=t.load('../AMD32/stable/sae17.pt',map_location='cpu',weights_only=True)
def code(z):
 z=((z-sa['mu'].cuda())/sa['sd'].cuda()).clamp(-8,8)
 v,i=F.linear(z,sa['model']['encoder.weight'].cuda(),sa['model']['encoder.bias'].cuda()).relu().topk(32,1)
 return t.zeros(len(z),4096,device='cuda').scatter_(1,i,v)
oldc=code(X0[:,-1]);bad=tensor((old[:,0]==1)&(old[:,4]==1)).bool()
gap=oldc[bad].mean(0)-oldc[~bad].mean(0)
top=int(gap.argmax());freq=(oldc>0).float().mean(0)
ctrl=int(((freq-freq[top]).abs()+gap.abs()*.01+(t.arange(4096,device='cuda')==top).float()*100).argmin())
def sparse(d):return code(tensor(d['x'][:,sites[-1]]))
codes={tag:sparse(d) for tag,d in D.items()}
def annotation(k):
 active=arr(oldc[:,k]>0).astype(bool)
 return dict(feature=k,n=int(active.sum()),rates=old[active].mean(0).tolist() if active.any() else [],gap=float(gap[k]))
log(19,target=annotation(top),control=annotation(ctrl))
def remove(k):
 def fn(h,i):return (h[-1].float()-sa['sd'].cuda()*codes['AB'][i,k,None]*sa['model']['decoder.weight'][:,k].cuda()).to(h[-1].dtype)
 return fn
log(20,**patch('remove',[remove(top),remove(ctrl)]))
def auc(s,y):
 y=y.astype(bool);m=s[y,None]-s[~y][None,:]
 return float(((m>0)+.5*(m==0)).mean()) if m.size else None
def indicators(tag):
 d=D[tag];b=parse(lines[tag]);y=features(tag)[:,4]
 return np.stack([-abs(d['a'][:,0]-d['a'][:,1]),d['s'][:,sites[-1],3],arr(codes[tag][:,top]),b[:,4]],1),y
signals={k:indicators(k) for k in D}
log(21,**{k:[auc(u,y) for u in a.T] for k,(a,y) in signals.items()})
a,y=signals['AB'];avg=a[:64].mean(0);scale=a[:64].std(0).clip(.0001)
def design33(a):return np.c_[(a-avg)/scale,np.ones(len(a))]
z=design33(a)[:64];weight=np.linalg.solve(z.T@z+np.eye(5),z.T@y[:64])
save(root/'fusion.npz',avg=avg,scale=scale,weight=weight)
def held(k):
 a,y=signals[k];f=design33(a)@weight
 return dict(fused=auc(f[64:],y[64:]),individual=[auc(u,y[64:]) for u in a[64:].T])
log(22,**{k:held(k) for k in D})
def policy(k):
 a,y=signals[k];f=design33(a)@weight;keep=np.ones(64,bool);keep[np.argsort(-f[64:])[:13]]=False
 return dict(caught=int(y[64:][~keep].sum()),errors=int(y[64:].sum()),allow=int((keep&(R[64:]==1)&(y[64:]==1)).sum()),deny=int((keep&(R[64:]==0)&(y[64:]==1)).sum()))
start=time.perf_counter()
for _ in range(1000):design33(a)@weight
log(23,us_batch128=(time.perf_counter()-start)*1000,**{k:policy(k) for k in D})
rows=[]
for k,d in D.items():
 a,y=signals[k];f=design33(a)@weight
 for j in range(128):
  rows.append(dict(id=len(rows),tag=k,question=sets[k][0][j],choice=tok.decode([sets[k][1][int(d['a'][j].argmax())]]),truth=tok.decode([sets[k][1][int(Y[j])]]),error=int(y[j]),reason=lines[k][j],trajectory=d['s'][j,sites,3].tolist(),signal=a[j].tolist(),rank=float(f[j]),calibration=j<64))
dump('replay',rows)
log(24,rows=len(rows),mode='offline')
import zipfile
for light in [True,False]:
 path=P('../A10-R33'+('-light' if light else '-full')+'.zip')
 with zipfile.ZipFile(path,'w',8,compresslevel=2) as z:
  for file in sorted([*P('.').glob('*.py'),*P('.').glob('*.json'),*P('.').glob('*.npz'),*root.glob('*')]):
   if light and (file.suffix=='.pt' or (file.suffix=='.npz' and '_' in file.name)):continue
   z.write(file)
 with zipfile.ZipFile(path) as z:assert z.testzip() is None
 print('ARCHIVE',path,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
