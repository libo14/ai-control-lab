import torch as t,numpy as np,json
from pathlib import Path
def probe(x,y,n,v,folder):
 d=Path(folder);d.mkdir(exist_ok=True)
 t.set_num_threads(3)
 x=t.as_tensor(x,dtype=t.float32)
 y=t.as_tensor(y,dtype=t.float32)
 report={}
 for layer in range(x.shape[1]):
  z=x[:,layer];mu=z[:n].mean(0);sd=z[:n].std(0).clamp_min(.00001)
  z=((z-mu)/sd).clamp(-8,8)
  def fit(a,name):
   center=a[:n].mean(0);a=a-center
   scale=a[:n].square().sum(1).mean().sqrt().clamp_min(1e-6)
   a=a/scale
   w=a[:n].T@t.linalg.solve(a[:n]@a[:n].T+.1*t.eye(n),y[:n]-.5)
   scores=a@w
   pred=scores>=0
   rep=dict(val=int((pred[n:v]==y[n:v]).sum()),test=int((pred[v:]==y[v:]).sum()),scores=scores[v:].tolist())
   if folder=='probe':
    rep['pairs']=int((pred[v:]==y[v:]).view(-1,2).all(1).sum())
   report[f'{layer}_{name}']=rep
   return dict(center=center,scale=scale,w=w)
  def single(a,name):
   idx=int(((y[:n]-.5)@a[:n]).abs().argmax())
   w=fit(a[:,idx:idx+1],name)
   w['idx']=idx
   report[f'{layer}_{name}']['idx']=idx
   return w
  raw=fit(z,'raw');coord=single(z,'coord')
  for seed in [261,262,263]:
   t.manual_seed(seed)
   enc=t.nn.Linear(z.shape[1],512)
   dec=t.nn.Linear(512,z.shape[1],bias=False)
   dec.weight.data.copy_(enc.weight.T)
   def code(a):
    h=enc(a).relu()
    s,i=h.topk(16,dim=-1)
    return t.zeros_like(h).scatter(1,i,s)
   opt=t.optim.AdamW([*enc.parameters(),*dec.parameters()],lr=.003)
   for i in range(100):
    q=z[t.randint(n,(32,))]
    loss=(dec(code(q))-q).square().mean()
    opt.zero_grad();loss.backward();opt.step()
   with t.no_grad():
    c=code(z);sae=fit(c,'sae'+str(seed));feat=single(c,'feat'+str(seed))
    report[f'{layer}_sae{seed}']['fve']=float(1-(dec(c[v:])-z[v:]).square().sum()/z[v:].square().sum())
    p=d/f'L{layer}_{seed}.pt'
    t.save(dict(mu=mu,sd=sd,raw=raw,coord=coord,sae=sae,feature=feat,encoder=enc.state_dict(),decoder=dec.state_dict()),p.with_suffix('.part'))
    p.with_suffix('.part').replace(p)
    assert t.equal(t.load(p,weights_only=True)['sae']['w'],sae['w'])
  print(layer,[(k,r['test']) for k,r in report.items() if k.startswith(str(layer)+'_')])
 (d/'metrics.json').write_text(json.dumps(report))
if __name__=='__main__':
 b=Path('../../restored17')
 rows=json.loads((b/'main.json').read_text(encoding='utf8'))[::2]
 assert [r['split'] for r in rows]==['train']*120+['val']*40+['test']*40
 probe(np.load(b/'resume/main_full.npy')[::2],[r['has_restricted'] for r in rows],120,160,'historical')
