import json,numpy as np,zipfile,io,sys
from pathlib import Path
z=zipfile.ZipFile('Replay28.zip' if Path('Replay28.zip').exists() else 'Replay28-q2.zip')
assert z.testzip() is None
def j(f):return json.loads(z.read(f+'.json'))
def n(f):return np.load(io.BytesIO(z.read(f+'.npz')))
out={}
models=('ink','q4','q2') if 'extra_ink/out.json' in z.namelist() else ('q2',)
for k in models:
 d='extra_'+k+'/'
 r='restore_'+k+'/'
 records=j(d+'records');a=n(d+'score')
 assert len(records)==384
 truth=a['y']
 assert all(np.array_equal(truth,[v['letter'] for v in records[i:i+96]]) for i in range(0,384,96))
 cross=j(d+'out')
 for i,v in enumerate(['original','repeat','reorder','zh']):
  y=a['a'][i].argmax(1)
  assert cross[v]['correct']==int(sum(y==truth))
  assert cross[v]['changed']==int(sum(y!=a['a'][0].argmax(1)))
  assert cross[v]['group']==int((y==truth).reshape(-1,4).all(1).sum())
  for feature,score in [('probe',a['score'][i]),('margin',-abs(np.diff(a['a'][i],axis=1).ravel()))]:
   for b in (0,1):
    ix=np.where(a['rev']==b)[0];top=ix[np.argsort(-score[ix],kind='stable')[:10]]
    assert cross[v][feature][b]==sum(y[top]!=truth[top])
 restored=j(r+'restore')
 fs=[n(r+f'feedback{i:02}') for i in range(0,96,8)]
 def logp(v):
  v=v.astype(float)
  return v-np.logaddexp(v[:,:1],v[:,1:])
 def combine(key):return np.concatenate([f[key] for f in fs])
 o=combine('baseline');l=logp(o)
 for key in fs[0].files:
  v=combine(key)
  assert int(sum(v.argmax(1)==truth))==restored[key]['correct']
  assert int(sum(v.argmax(1)!=o.argmax(1)))==restored[key]['flips']
  np.testing.assert_allclose((np.exp(l)*(l-logp(v))).sum(1).mean(),restored[key]['kl'],atol=1e-9)
 out[k]=dict(cross=cross,restore=restored)
 print(k,[v['correct'] for v in cross.values()],restored['identity'],restored['multi_generated'])
Path('extra_check.json').write_text(json.dumps(out,indent=1))

