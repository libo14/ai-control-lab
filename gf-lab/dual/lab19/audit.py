from pathlib import Path
import numpy as np,json,hashlib,zipfile,io
def read(p):return json.loads(Path(p).read_bytes())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
sources=read("pairs21.json")
assert len(sources)==876
result={}
for tag in ('mini','q4'):
 z=zipfile.ZipFile('../Dual17-'+tag+'.zip')
 rows=json.loads(z.read(tag+'_pairs.json'))
 assert all(a[k]==b[k] for a,b in zip(rows,sources,strict=True) for k in ['id','mark','truth'])
 y=np.array([r['h']!=r['c'] for r in rows[600:]])
 target=np.array(['ABCD'.index(r['mark'])*8+'ABCD'.index(r['h'])*2+int(r['c']!=r['h']) for r in rows[600:]])
 result[tag]={}
 for family in ('','aux'):
  group=[]
  for seed in (1729,1730,1731):
   source=Path(f'{family}{seed}')
   if not source.exists():continue
   d=read(source/(tag+'_pilot.json'))
   for run in d:
    pred=np.load(source/(tag+str(run['step'])+'_pred.npy'),allow_pickle=False)
    assert pred.shape==(276,) and pred.min()>=0 and pred.max()<32
    flag=(pred%2==1)
    assert (run['hits'],run['tp'],run['fp'],run['exact'])==((flag==y).sum(),(flag&y).sum(),(flag&~y).sum(),(pred==target).sum())
   assert d[0]['hits']==d[2]['hits'] and d[3]['hits']==d[1]['hits']
   group.append(d)
  if not group:continue
  assert len(group)==3
  result[tag][family or 'recon']=group
  print(tag,family,[(r[1]['hits'],r[1]['tp'],r[1]['fp'],round(r[1]['fvu'],4)) for r in group])
 if Path(f'free/{tag}_scores.json').exists():
  import re
  result[tag]['free']=read(f'free/{tag}_scores.json')
  for run in result[tag]['free']:
   items=read(f"free/{tag}{run['step']}_texts.json")
   mask=np.array([bool(re.fullmatch('标记[A-D]，选择[A-D]，(保持|改变)。',s)) for s in items])
   flag=np.array(['改变' in s for s in items])
   assert (mask.sum(),sum((flag==y)&mask),sum(mask&flag&y),sum(mask&flag&~y))==(run['valid'],run['hits'],run['tp'],run['fp'])
def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
x=unit(np.load('h21.npy').astype(float))
for f,a,y in [('community_score.json',x[600:],'community_recon.npy'),('score600.json',x[600:],'recon600.npy'),('score0.json',x[:600],'recon0.npy')]:
 if not Path(f).exists():continue
 scores=read(f);b=unit(np.load(y).astype(float))
 fve=lambda b:1-((a-b)**2).sum()/((a-a.mean(0))**2).sum()
 assert np.allclose([scores['cos'],scores['fve'],scores['shift']],[(a*b).sum(1).mean(),fve(b),fve(np.roll(b,1,axis=0))],atol=1e-5)
 print(f,scores)
for z in Path('.').glob('A19-*.zip'):
 assert zipfile.ZipFile(z).testzip() is None
Path('audit.json').write_text(json.dumps(result,indent=2))

