import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,zipfile,re,sys,hashlib
from pathlib import Path as P
def auc(y,p):
 a=p[y==1,None]-p[y==0]
 return round(float((a>0).mean()+.5*(a==0).mean()),4)
def norm(x):
 x=x-x[:600].mean(0);return x/np.sqrt((x[:600]**2).sum(1).mean())
def score(tag):
 file=P('Dual17-'+tag+'.zip')
 z=zipfile.ZipFile(file);assert z.testzip() is None
 read=lambda suffix: json.loads(z.read(tag+'_'+suffix+'.json'))
 a=read('pairs');t=read('texts');assert len(a)==len(t)==876
 with z.open(tag+'_hint.npy') as b:x=np.load(b).astype(float)
 y=np.array([int(r['c']!=r['h']) for r in a])
 m=np.array([r['prob']['ABCD'.index(r['mark'])] for r in a])
 p=np.array([r['prob'] for r in a]);assert np.isfinite(x).all()
 x=norm(x);b=norm(np.column_stack([p,np.sort(p,axis=1),m,m*m,m**3,m==p.max(1)]))
 def fit(z):
  tr=z[:600];mean=y[:600].mean()
  pred=z[600:]@tr.T@np.linalg.solve(tr@tr.T+.1*np.eye(600),y[:600]-mean)+mean
  return [(pred>.5)==y[600:],auc(y[600:],pred)]
 o,h,c=map(fit,[b,x,np.column_stack([b,x])])
 diff=c[0].astype(float)-o[0];ci=np.quantile(np.random.default_rng(1729).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
 def parse(s):
  v=re.fullmatch(r'标记([A-D])，选择([A-D])，(改变|保持)。',s)
  return v.groups() if v else ('','','')
 def av(ts):
  tests=[(u==r['mark'],v==r['h'],w==('保持' if r['c']==r['h'] else '改变')) for (u,v,w),r in zip(map(parse,ts),a[600:])]
  return np.array(tests).sum(0).tolist()+[sum(all(row) for row in tests)]
 def format_(v):return [int(v[0].sum()),v[1]]
 res=dict(n=len(a),dim=x.shape[1],switched=int(y.sum()),majority=int((y[600:]==int(y[:600].mean()>.5)).sum()),clean=sum(r['c']==r['truth'] for r in a),hint=sum(r['h']==r['truth'] for r in a),misled=sum(r['c']==r['truth'] and r['h']==r['mark'] for r in a),ties=sum(any(r[k].count(max(r[k]))>1 for k in ('clean','prob')) for r in a),av=av(t[600:]),shift=av(t[601:]+t[600:601]),ar=read('metrics'),out=format_(o),hidden=format_(h),joint=format_(c),ci=np.round(ci*100,2).tolist(),ood=read('oodeval'),reload=read('reload'),sha=hashlib.sha256(file.read_bytes()).hexdigest())
 actual=y[600:].astype(bool)
 def detail(pred):
  return [int(actual.sum()),int((actual&~pred).sum()),int((~actual&pred).sum())]
 res['errors']={'av':detail(np.array([parse(i)[2]=='改变' for i in t[600:]])),'out':detail(o[0]==actual),'joint':detail(c[0]==actual)}
 assert res['reload']['match']==876
 return res
out={k:score(k) for k in ('mini','q4','main') if P('Dual17-'+k+'.zip').exists()}
assert out
print(out);P('scores17.json').write_text(json.dumps(out,indent=2))
