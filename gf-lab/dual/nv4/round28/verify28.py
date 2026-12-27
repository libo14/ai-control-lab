from pathlib import Path
import zipfile,json,io,hashlib,sys
import numpy as np
def normalize(x):return x/np.maximum(1e-9,np.linalg.norm(x,axis=1,keepdims=True))
def auroc(scores,y):
 a=scores[y,None]-scores[~y]
 return float(((a>0)+.5*(a==0)).mean()) if a.size else None
def verify(tag):
 z=zipfile.ZipFile(f'Evidence28-{tag}.zip')
 def j(k):return json.loads(z.read(k+'.json'))
 def n(k):return np.load(io.BytesIO(z.read(k+'.npz')))
 def getx():
  if tag=='q4':return np.concatenate([np.load(f'Vectors28-{i}.npz')['bf'] for i in range(2)])
  return n('extract_new')['bf']
 X=(getx().astype('<u4')<<16).view('<f4')
 assert np.isfinite(X).all() and len(X)==576
 pred=n('extract_new')['a'].argmax(1)
 rows=j('new28')
 y=np.array([v['letter'] for v in rows]);err=pred!=y;rev=np.array([v['reverse'] for v in rows])[480:]
 risk=n('risks')
 assert np.array_equal(risk['error'],err[480:])
 data={'shape':list(X.shape),'auroc':{},'exact':{},'decoding':[]}
 def fit(v,file,target):
  h=normalize(v.astype(float)-v[:384].mean(0,dtype=float))
  b=h[:384];bias=target[:384].mean()
  w=b.T@np.linalg.solve(b@b.T+np.eye(384),target[:384]-bias)
  saved=n(file)
  np.testing.assert_allclose(w,saved['w'],rtol=2e-6,atol=1e-8)
  return h@w+bias
 for i in range(X.shape[1]):
  p=fit(X[:,i],'probe'+str(i),err)
  np.testing.assert_allclose(p[480:],risk['linear'+str(i)],atol=1e-7)
  dec=fit(X[:,i],'letter'+str(i),y)
  data['decoding'].append(int(sum((dec[480:]>.5)==y[480:])))
  h=n('features'+str(i))
  for key in ['random','h']:
   np.testing.assert_allclose(fit(h[key],key+'Probe'+str(i),err)[480:],risk[key+str(i)],atol=1e-7)
 assert data['decoding']==j('summary')['decoded_correct']
 for key in ['last','multi']:
  txt=j('av'+key+'_texts')[96:]
  label=['深度'+str(r['depth'])+'，选择'+'AB'[int(a)]+'，'+('错误' if e else '正确')+'。' for r,a,e in zip(rows[480:],pred[480:],err[480:])]
  exact=sum(a==b for a,b in zip(txt,label));assert exact==j('summary')['expl'][key]['generated']['exact']
  data['exact'][key]=exact
  data['correctness_'+key]=sum(('错误' if e else '正确') in t for e,t in zip(err[480:],txt))
 for k in j('summary')['top10']:
  data['auroc'][k]=auroc(risk[k],err[480:])
 def rank(s):return np.array([((s[:384]<v).sum()+.5*(s[:384]==v).sum())/384 for v in s[480:]])
 v=n('extract_new')['a'];margin=-abs(v[:,0]-v[:,1])
 joint=(rank(margin)+rank(p)+risk['textmulti'])/3
 np.testing.assert_allclose(joint,risk['joint'],atol=1e-8)
 if j('parity')['route']:
  a=n('extract_new')['router']
  prob=np.exp(a-a.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
  np.testing.assert_allclose(fit(prob,'expertProbe',err)[480:],risk['route'],atol=1e-6)
  top=np.sort(a[480:],axis=1)
  data['router_tied_at_8']=int(sum(top[:,-8]==top[:,-9]))
  data['top8_experts']=np.argsort(j('summary')['route']['freq'])[::-1][:8].tolist()
 print(tag,data['shape'],data['decoding'],data['exact'])
 Path('verify_'+tag+'.json').write_text(json.dumps(data,indent=2))
for k in sys.argv[1:]:verify(k)
