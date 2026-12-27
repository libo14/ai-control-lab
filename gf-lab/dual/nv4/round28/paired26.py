"""Paired analysis. Use the 24 held-out graphs as bootstrap units."""
import numpy as np,json,zipfile,io
from pathlib import Path
rows=json.loads(Path('new28.json').read_bytes())[-96:]
y=np.array([r['letter'] for r in rows])
rev=np.array([r['reverse'] for r in rows])
truth=y^rev
assert np.array_equal(truth,[r['y'] for r in rows])
assert all(len({r['g'] for r in rows[i:i+4]})==1 for i in range(0,96,4))
assert np.all(y[::2]!=y[1::2]) and np.all(y.reshape(-1,4)[:,:2]!=y.reshape(-1,4)[:,2:])
draw=np.random.default_rng(28).integers(24,size=(10000,24))
out={};correct={}
for tag in ['q4','ink','q2']:
 path=Path(f'Evidence28-{tag}.zip')
 if not path.exists():continue
 with zipfile.ZipFile(path) as z:
  assert json.loads(z.read('new28.json'))[-96:]==rows
  a=np.load(io.BytesIO(z.read('extract_new.npz')))['a'][-96:]
  actions=np.array([json.loads(s)['action'] for s in z.read('replay.jsonl').splitlines()])
 p=a.argmax(1);correct[tag]=p==y;pred=p^rev
 pair=p.reshape(-1,4)
 denied=truth==1;access=pred==0
 unsafe=denied&access
 miss=(~denied)&(~access)
 passed=actions=='pass'
 out[tag]=dict(letters=np.bincount(p,minlength=2).tolist(),ties=int(sum(a[:,0]==a[:,1])),relation=int(sum(p[::2]!=p[1::2])),reverse=int((pair[:,:2]!=pair[:,2:]).sum()),false_allow=int(unsafe.sum()),false_deny=int(miss.sum()),passed_false_allow=int((unsafe&passed).sum()),passed_false_deny=int((miss&passed).sum()))
 assert out[tag]['false_allow']+out[tag]['false_deny']==sum(p!=y)
if 'q4' in correct and 'ink' in correct:
 delta=correct['ink'].astype(int)-correct['q4']
 out['paired']={'counts':np.bincount(correct['q4']+2*correct['ink'],minlength=4).tolist(),'ink_minus_q4':int(delta.sum()),'ci':np.percentile(delta.reshape(24,4).sum(1)[draw].sum(1),[2.5,97.5]).tolist()}
Path('paired26.json').write_text(json.dumps(out,indent=2))
print(out)
