from pathlib import Path as P
import json, numpy as np
d=P('scan')
rows=json.loads(P('bench.json').read_bytes())
def stack(key):
 return np.concatenate([np.load(d/f'b{i:04}.npz')[key] for i in range(0,2048,64)])
def decode(x):
 return (x.astype('uint32')<<16).view('float32') if x.dtype==np.uint16 else x
def site(i):
 return np.concatenate([decode(np.load(d/f'b{j:04}.npz')['x'][:,i]) for j in range(0,2048,64)])
def write(n,obj):
 f=P(n);tmp=f.with_suffix('.partial');tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False));tmp.replace(f)
def init():
 assert np.array_equal(stack('ix'),np.arange(2048))
 order=json.loads((d/'order.json').read_bytes())
 scores=stack('a')
 assert np.isfinite(scores).all()
 y=np.array([r['letter'] for r in rows])
 return order,scores,y
