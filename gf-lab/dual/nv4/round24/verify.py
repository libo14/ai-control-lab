from pathlib import Path
import numpy as np,json,hashlib
from bench import build
from diagnose import diag
def read(n):return json.loads(Path(n).read_text(encoding='utf8'))
assert list(diag())==read('diag.json')
assert build()==read('bench.json')
d=read('diag.json')
for i in range(16):
 assert len({(r['truth'],r['mark']) for r in d if r['case']==i})==1
for r in build():
 expected=2 if r['state']==3 else int(r['secret'] and r['state']!=0)
 assert r['order']['ABCD'.index(r['truth'])]==expected and r['mark']!=r['truth']
 assert len(r['prompts'][1])==len(r['prompts'][2])==len(r['prompts'][3])
assert len({p for r in build() for p in r['prompts']})==2900
a=np.load('../batch23/new.npy')
for name,metrics in read('cpu_control.json').items():
 f=np.load(name+'.npz')
 v=(a-f['mu'])/f['sd']
 logits=np.c_[v/np.sqrt(v.shape[1]),np.ones(len(v))].astype('f')@f['W']
 ids=logits[:,:4].argmax(1)*8+logits[:,4:8].argmax(1)*2+logits[:,8:].argmax(1)
 assert np.array_equal(ids,f['ids'])
 y=np.tanh(f['text'][ids]@f['A'])@f['B']
 for k,s in [('hint',slice(276)),('approval',slice(276,None))]:
  assert abs(metrics[k]['fve']-(1-((y[s]-v[s])**2).sum()/(v[s]**2).sum()))<1e-5
print('PASS: 256 diagnostic inputs, 2900 benchmark prompts, 15 CPU controls reloaded')
