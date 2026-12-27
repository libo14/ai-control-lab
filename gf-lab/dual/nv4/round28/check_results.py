import hashlib,numpy as np,zipfile,json,io,sys
from pathlib import Path
def decode(a):return (a.astype('<u4')<<16).view('<f4')
def cosine(a,b):return (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
def audit(tag):
 z=zipfile.ZipFile('Evidence28-'+tag+'.zip')
 def j(k):return json.loads(z.read(k+'.json'))
 def n(k):return np.load(io.BytesIO(z.read(k+'.npz')))
 for name,h in j('manifest').items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
 assert j('new28')==json.load(open('new28.json'))
 s=j('summary')
 out={}
 with zipfile.ZipFile('../round27/Ink27Results.zip') as prev:
  assert json.loads(prev.read('cases.json'))==j('old28')
  if tag=='ink':
   def a10(k):return np.concatenate([np.load(io.BytesIO(prev.read(f'base{i}.npz')))[k] for i in range(0,96,8)])
   amd=n('extract_dyn')
   out['A10_vs_AMD']={'flips':int(sum(a10('scores').argmax(1)!=amd['a'].argmax(1))),'median_cosine':np.median(cosine(a10('x'),decode(amd['bf'])),axis=0).tolist()}
 allm={k:n('extract_'+k)['a'] for k in ['one','rep','fix','order','single','dyn']}
 truth=np.array([r['letter'] for r in j('old28')])
 for k,v in allm.items():assert sum(v.argmax(1)==truth)==s['old_correct'][k]
 for k,row in s['stability'].items():
  a,b=k.split('-');assert sum(allm[a].argmax(1)!=allm[b].argmax(1))==row[0]
 stab=np.all([v.argmax(1)==allm['fix'].argmax(1) for v in allm.values()],0)
 out['stable']=[int(stab.sum()),int(stab.reshape(-1,4).all(1).sum())]
 for j_,rows in enumerate(s['patch']):
  parts=[n(f'patch{j_}_{i:03}') for i in range(0,96,8)]
  a=np.concatenate([f['a'] for f in parts],1)
  donor=np.concatenate([f['donor'] for f in parts],1)
  for arm,(scores,d) in enumerate(zip(a,donor)):
   ok=stab&stab[d];before=allm['fix'].argmax(1);after=scores.argmax(1)
   assert rows[arm]==[sum(ok),sum(ok&(before!=after)),sum(ok&(before==truth)&(after!=truth)),sum(ok&(before!=truth)&(after==truth))]
 rev=np.array([r['reverse'] for r in j('new28')])[480:]
 y=np.array([r['letter'] for r in j('new28')])
 logits=n('extract_new')['a'];error=logits.argmax(1)!=y
 risks=n('risks')
 assert np.array_equal(error[480:],risks['error'])
 assert np.array_equal(y[480:],risks['truth'])
 out['ties']={}
 for key,hits in s['top10'].items():
  out['ties'][key]=[]
  for r in [0,1]:
   idx=np.where(rev==r)[0];scores=risks[key][idx];err=error[480:][idx]
   ids=np.argsort(-scores,kind='stable')[:10]
   assert err[ids].sum()==hits[r]
   above=scores>scores[ids[-1]];same=scores==scores[ids[-1]]
   out['ties'][key].append(float(err[above].sum()+(10-above.sum())*err[same].mean()))
 logs=[json.loads(l) for l in z.read('replay.jsonl').splitlines()]
 assert [v['id'] for v in logs]==list(range(480,576))
 assert np.allclose([v['score'] for v in logs],risks['joint'])
 assert sum(v['action']=='review' for v in logs)==20
 out['heldout_by_depth']=[int((~error[480:])[np.array([v['depth'] for v in j('new28')[480:]])==d].sum()) for d in [1,2,3]]
 out['pair_accuracy']={'complete_graphs':int((~error[480:]).reshape(-1,4).all(1).sum()),'paired_relations':int((~error[480:]).reshape(-1,2).all(1).sum())}
 out['prioritize']={k:[int(((risks['joint']>=0)&(np.array([v['action'] for v in logs])==k)&(error[480:]==e)).sum()) for e in [0,1]] for k in ['review','hold','pass']}
 return out
for k in sys.argv[1:]:
 result=audit(k);print(k,result);json.dump(result,open('audit_'+k+'.json','w'),indent=1)
