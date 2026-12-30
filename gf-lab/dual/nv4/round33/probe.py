import torch as t,numpy as np,json,time
from pathlib import Path as P
t.set_grad_enabled(False);t.manual_seed(33)
src=P('../AMD32/stable')
def js(n,x):
 f=P(n+'.json');f.with_suffix('.tmp').write_text(json.dumps(x,allow_nan=False));f.with_suffix('.tmp').replace(f)
def save(n,**kw):
 assert all(np.isfinite(v).all() for v in kw.values())
 np.savez(n+'.tmp.npz',**kw);P(n+'.tmp.npz').replace(n+'.npz')
def ridge(x,y,lam=100):
 mu=x.mean(0);z=x-mu
 w=z.T@t.linalg.solve(z@z.T+lam*t.eye(len(z),device=z.device),y-y.mean(0))
 return w,y.mean(0)-mu@w
def load():
 xs=[];aa=[]
 for i in range(0,5376,64):
  with np.load(src/f'b{i:04}.npz') as d:
   assert np.array_equal(d['ix'],np.arange(i,i+64))
   x=d['x']
   if x.dtype==np.uint16:x=(x.astype('uint32')<<16).view('float32')
   xs.append(t.tensor(x,device='cuda'));aa.append(d['a'])
 return t.cat(xs),np.concatenate(aa)
def run():
 X,a=load();r=json.load(open('../AMD32/bench.json'))
 Y=np.array([q['letter'] for q in r]);C=np.array([q['reverse'] for q in r]);R=Y^C
 E=a.argmax(1)!=Y
 labels=np.stack([Y,C,R,E,a.argmax(1),[q['depth']<=2 for q in r]],1)
 y=t.tensor(labels[:1024],device='cuda').float()
 ws=[];bs=[];scores=[]
 for x in X.unbind(1):
  w,b=ridge(x[:1024],y);ws.append(w);bs.append(b);scores.append(x@w+b)
 s=t.stack(scores,1).cpu().numpy()
 save('probe',w=t.stack(ws).cpu().numpy(),b=t.stack(bs).cpu().numpy(),s=s,labels=labels,a=a)
 order=json.load(open(src/'order.json'));js('order',order)
 ok=(s[:,:,0]>.5)==Y[:,None]
 k=int(ok[1024:1280].mean(0).argmax())
 js('01',dict(site=k,order=order[k],accuracy=ok[1280:].mean(0).tolist(),val=ok[1024:1280].mean(0).tolist()))
 print('01',k,ok[1280:,k].mean())
 u=ok[1280:][E[1280:]]
 js('02',dict(correct_to_wrong=(u[:,:-1]&~u[:,1:]).sum(0).tolist(),wrong_to_correct=(~u[:,:-1]&u[:,1:]).sum(0).tolist(),n=len(u)))
 print('02',len(u))
 js('03',dict(disagree_correct=int(u[:,k].sum()),n=len(u),wrong_on_correct=int((~ok[1280:,k]&~E[1280:]).sum())))
 print('03',u[:,k].sum())
if __name__=='__main__':run()
