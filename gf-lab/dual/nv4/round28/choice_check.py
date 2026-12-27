import zipfile,json,numpy as np,io,hashlib,re
from pathlib import Path
p=Path('Choice28-q2.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='fbed3636a2fbdfdac3786819ad6227ec78998e80a3b6d0d7f374568c4027bc0f'
z=zipfile.ZipFile(p)
assert z.testzip() is None
old=zipfile.ZipFile('Replay28-q2.zip')
def collect(z,d):
 batches=[np.load(io.BytesIO(z.read(f'{d}_q2/feedback{i:02}.npz'))) for i in range(0,96,8)]
 return {k:np.concatenate([b[k] for b in batches]).astype(float) for k in batches[0].files}
a=collect(z,'choice')
b=collect(old,'restore')
truth=np.load(io.BytesIO(old.read('extra_q2/score.npz')))['y']
summary=json.loads(z.read('choice_q2/restore.json'))
def lp(x):return x-np.logaddexp(x[:,:1],x[:,1:])
base=lp(a['baseline'])
for k,x in a.items():
 if k in b:np.testing.assert_array_equal(x,b[k])
 v=summary[k]
 assert sum(x.argmax(1)!=base.argmax(1))==v['flips']
 assert sum(x.argmax(1)==truth)==v['correct']
 assert abs((np.exp(base)*(base-lp(x))).sum(1).mean()-v['kl'])<1e-9
ev=zipfile.ZipFile('Evidence28-q2.zip')
for m in ['last','multi']:
 lines=json.loads(ev.read('av'+m+'_texts.json'))[-96:]
 choice=np.array(['AB'.index(re.search('选择([AB])',s)[1]) for s in lines])
 for key in ['generated','center','opposite']:
  print(m,key,sum(choice!=a[m+'_'+key].argmax(1)))
 print('disagreement',sum(a[m+'_generated'].argmax(1)!=a[m+'_center'].argmax(1)))

