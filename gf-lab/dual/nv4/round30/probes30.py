from data30 import *
order,scores,y=init()
tr=slice(0,1536);va=slice(1536,1792);te=slice(1792,2048)
pred=scores.argmax(1);err=(pred!=y).astype(float)
gap=-abs(scores[:,1]-scores[:,0])
def auc(s,e):
 a=s[e==1,None]-s[e==0]
 return float(((a>0)+.5*(a==0)).mean()) if a.size else None
def hit(s,e):
 return int(sum(e[j][np.argsort(-s[j],kind='stable')[:25]].sum() for j in [np.where(reverse[te]==r)[0] for r in [0,1]]))
reverse=np.array([r['reverse'] for r in rows])
def norm(h):return h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-10)
def metric(s):
 return dict(val=auc(s[va],err[va]),test=auc(s[te],err[te]),hits=hit(s[te],err[te]))
def bootstrap(a,b):
 rng=np.random.default_rng(30);delta=[]
 for it in range(5000):
  i=(rng.integers(0,64,(64,1))*4+np.arange(4)).ravel()
  va=auc(a[te][i],err[te][i]);vb=auc(b[te][i],err[te][i])
  if va!=None and vb!=None:delta.append(va-vb)
 return np.percentile(delta,[2.5,97.5]).tolist()
old=np.load('frozen.npz')
X=site(order.index([17,3]))
frozen=norm(X-old['mu'])@old['w']+old['c']
report=dict(correct=int(sum(pred[te]==y[te])),ties=int((gap[te]==0).sum()),margin=metric(gap),frozen=metric(frozen),paired_auc_ci=bootstrap(frozen,gap))
write('primary.json',report);print('PRIMARY',report)
# Load each batch only once to a temporary mmap, use FP64 in the ridge solve.
import tempfile
tmp=tempfile.TemporaryFile(dir='/tmp')
shape=(2048,len(order),X.shape[1])
tmp.truncate(np.prod(shape).item()*4)
M=np.memmap(tmp,dtype='float32',mode='r+',shape=shape)
for i in range(0,2048,64):M[i:i+64]=decode(np.load(d/f'b{i:04}.npz')['x'])
probes=[];states={}
for k,o in enumerate(order):
 x=M[:,k].astype(float);mu=x[tr].mean(0);x=norm(x-mu)
 t=np.stack([err,y,pred],1);c=t[tr].mean(0)
 w=x[tr].T@np.linalg.solve(x[tr]@x[tr].T+np.eye(1536),t[tr]-c)
 v=x@w+c
 probes.append(dict(site=o,**metric(v[:,0]),truth_auc=auc(v[te,1],y[te]),choice_auc=auc(v[te,2],pred[te])))
 states[str(k)+'_mu']=mu.astype('f');states[str(k)+'_w']=w.astype('f');states[str(k)+'_c']=c;states[str(k)+'_out']=v
 print('SITE',k,probes[-1])
best=max(range(len(order)),key=lambda j:probes[j]['val'])
write('sites.json',dict(best=best,order=order,probes=probes))
np.savez('probes.part.npz',**states,frozen=frozen,gap=gap,pred=pred,y=y);P('probes.part.npz').replace('probes.npz')
# Static SVG. No network, JavaScript or external fonts required.
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 295"><rect width="100%" height="100%" fill="#f6f9f7"/>']
def text(x,y,v,col='#122c38',size=15):
 s.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-family="sans-serif" font-size="{size}" fill="{col}">{v}</text>')
text(520,31,'Error AUROC  /  held-out 256  /  physical layer and execution number',size=20)
for i in range(24):
 x=64+40*i;text(x+19,63,i)
 for j in range(1,4):
  y0=76+54*(j-1)
  if i==0:text(30,y0+28,'#'+str(j))
  if [i,j] not in order:continue
  k=order.index([i,j]);v=probes[k]['test']
  col='#%02x%02x%02x'%tuple(int(a+(b-a)*min(1,max(0,(v-.4)/.45))) for a,b in zip([244,226,193],[0,97,88]))
  border='#c4481a' if k==best else 'none'
  s.append(f'<rect x="{x}" y="{y0}" width="38" height="48" rx="4" fill="{col}" stroke="{border}" stroke-width="3"/>')
  text(x+19,y0+28,f'{v:.2f}','white' if v>.67 else '#091e25',13)
text(520,267,'Orange outline = validation choice. Blank = no such execution. Higher scores indicate better error ranking.')
P('heatmap.svg').write_text(''.join(s))
