from data25 import *
import zipfile,hashlib
for f in ['A10-25.zip','A10-25checks.zip']:
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None
  for k in z.namelist():
   if k!='after.log':assert Path(k).read_bytes().replace(b'\r\n',b'\n').rstrip()==z.read(k).replace(b'\r\n',b'\n').rstrip(),k
a,b=map(read,['parity.json','rocm.json'])
assert len(a)==len(b)==27 and all(u[:2]==v[:2] and u[3:]==v[3:]==[0,0] and max(u[2],v[2])<1e-4 for u,v in zip(a,b))
print('CUDA/ROCm max errors',max(u[2] for u in a),max(u[2] for u in b))
assert len(read('receipts25.json'))==800
for r in read('receipts25.json'):
 assert r['received']==([] if r['hold'] else [draft[r['i']]])
 assert not (r['hard'] and r['review'])
for k in ['test','extra']:
 d=read('delivery.json')[k]
 assert d['paired']['net']==d['T']['miss']-d['T+H']['miss']
 assert all(d[m]['review']==len(splits[k])//10 for m in ['R','T','H','T+H'])
for prefix in ['','text_']:
 import re
 model=np.load(prefix+'students.npz')
 scores=np.load(prefix+'predictions.npz')
 lines=[re.sub('[A-Z]{2}[0-9]{4}','#',s.split('。',1)[1]) for s in draft]
 x=np.array([[float(v in s) for v in model['vocab']] for s in lines])
 x/=np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))
 for key in scores.files:
  if key=='teacher':continue
  ps=[]
  for seed in (251,252,253):
   name=key+str(seed)
   ps.append(1/(1+np.exp(-(np.tanh(x@model[name+'A'])@model[name+'B'][:,0]))))
  assert np.allclose(np.mean(ps,0),scores[key])
print('48 student states and 800 receipts verified')
