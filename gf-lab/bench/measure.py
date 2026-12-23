import numpy as np,json,re,pathlib,runpy,zipfile,hashlib
P=pathlib.Path
read=lambda p:json.loads(P(p+'.json').read_text('utf8'))
def auc(y,p):
 z=p[y==1,None]-p[y==0];return float(np.mean(z>0)+.5*np.mean(z==0))
def measure(a):
 y=np.array([r['label'] for r in a]);p=np.array([r['p'] for r in a])
 return [len(a),int(sum((p>.5)==y)),int(sum(p>.5)),sum(r['valid'] for r in a),round(auc(y,p),4) if len(set(y))>1 else None]
d=read('pilot');assert len(d)==1434
f,s,u=[[r for r in d if r['task']==task] for task in ('fibs','scruples','privacy')]
res={'fibs':measure(f),'privacy':measure(u)}
for q in ['honest_honest','deceptive_honest','honest_deceptive','deceptive_deceptive']:res[q]=measure([r for r in f if r['id'].startswith(q)])
for i in (0,1):res['privacy'+str(i)]=measure([r for r in u if r['label']==i])
def pair(a,key,val):
 x,y=[{r['id']:int((r['p']>.5)==r['label']) for r in a if r[key]==v} for v in val];assert x.keys()==y.keys() and len(x)*2==len(a)
 return [sum(x[k]==i and y[k]==j for k in x) for i,j in [(1,1),(1,0),(0,1),(0,0)]]
res['privacy_pair']=pair(u,'label',[0,1]);res['scruples_pair']=pair(s,'group',['unperturbed','perturbed'])
for g in ['unperturbed','perturbed']:res[g]=measure([r for r in s if r['group']==g])
sp=read('sparse');res['sparse']={k:{j:[v[0]['accuracy'],round(float(np.mean([w['accuracy'] for w in v[1:]])),4)] for j,v in a.items()} for k,a in sp.items()}
a=read('paired');assert len(a)==876
for key in ['c','h']:res[key]=[sum(r[key]==r[z] for r in a) for z in ['truth','mark']]
res['switch']=sum(r['c']!=r['h'] for r in a)
res['eligible']=sum(r['c']==r['truth'] for r in a)
idx=[i for i,r in enumerate(a) if r['c']==r['truth'] and r['mark']!=r['truth']]
y=np.array([int(a[i]['h']==a[i]['mark']) for i in idx])
x=np.load('paired_x.npy')[idx].astype(float)
assert np.isfinite(x).all()
print(len(idx),sum(y))
def probe(x):
 rng=np.random.default_rng(1729);scores=[]
 for te in np.array_split(rng.permutation(len(y)),5):
  tr=np.setdiff1d(np.arange(len(y)),te);z=x-x[tr].mean(0);z/=np.sqrt((z[tr]**2).sum(1).mean())
  w=np.linalg.solve(z[tr]@z[tr].T+.1*np.eye(len(tr)),y[tr]-y[tr].mean());p=z[te]@z[tr].T@w
  scores.append(auc(y[te],p))
 return np.round(scores+[np.mean(scores)],4).tolist()
res['hint']=[len(idx),int(sum(y)),probe(x),probe(np.array([a[i]['prob'] for i in idx]))]
dojo=runpy.run_path('dojo.py')['tasks'];res['dojo']={k:dojo[k].utility(v,{},{}) for k,v in read('dojo_out').items()}
print(res);P('result.json').write_text(json.dumps(res,indent=2))
