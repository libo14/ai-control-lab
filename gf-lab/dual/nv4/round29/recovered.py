from pathlib import Path as P
import io,json,zipfile,numpy as np,hashlib
p=P('A10-029-recovered.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='982707b7c04760f0a7499f4f1da9131b7b6c4f88714ad18ce8c463ca535f6cd0'
z=zipfile.ZipFile(p)
assert z.testzip() is None
assert z.read('inject28.py')==P('../round28/inject28_final26.py').read_bytes()
ink=z.read('Extra28-ink.zip')
assert hashlib.sha256(ink).hexdigest()=='ad5729e6f1c40bbcba3a9417068b68a61cd5fc3f243532cb748d86c5e3b4d2a1'
P('../round28/Extra28-ink.zip').write_bytes(ink)
f=[np.load(io.BytesIO(z.read(f'restore_q4/feedback{i:02}.npz'))) for i in range(0,96,8)]
a={k:np.concatenate([x[k] for x in f]) for k in f[0].files}
y=np.load(io.BytesIO(z.read('extra_q4/score.npz')))['y']
rec=json.loads(z.read('restore_q4/restore.json'))
for k,v in a.items():
 assert np.isfinite(v).all()
 assert (v.argmax(1)==y).sum()==rec[k]['correct']
 assert (v.argmax(1)!=a['baseline'].argmax(1)).sum()==rec[k]['flips']
print('agreement',sum(a['multi_generated'].argmax(1)==a['multi_center'].argmax(1)))
print('ink',json.loads(z.read('extra_ink/out.json')))
