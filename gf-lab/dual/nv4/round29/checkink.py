from pathlib import Path as P
import sys,json,hashlib,time,zipfile,numpy as np
r=P('restore_ink')
def hashfile(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check():
 info=json.loads((r/'spec.json').read_text())
 assert info['script']==hashfile(P('runink.py'))
 assert json.loads(P('new28.json').read_bytes())==json.loads(P('../AMD28/new28.json').read_bytes())
 names=json.loads((r/'design.json').read_text())['names']
 for i in range(0,96,8):
  p,q,f,c=[np.load(r/f'{k}{i:02}.npz') for k in ['base','loop','feedback','control']]
  for data in [p,q,f,c]:
   assert all(np.isfinite(data[key]).all() for key in data.files)
  assert np.array_equal(p['ix'],np.arange(576+i,584+i))
  assert p['x'].shape==c['x'].shape==(8,3,2304)
  assert sorted(q.files+f.files)==sorted(names)
  assert np.array_equal(f['baseline'],c['a'])
  assert all(v.shape==(8,2) for d in [q,f] for v in d.values())
 print('checked 48 batches',time.ctime(),flush=True)
def pack():
 files=[*sorted(r.glob('*.json')),*sorted(r.glob('*.npz')),P('new28.json'),P('runink.py'),P('runink.log'),P('checkink.py'),P('environment.json')]
 files=[f for f in files if f.name!='partial.npz']
 hashes={str(f):hashfile(f) for f in files}
 dest=P('../A10-029-ink.zip');tmp=dest.with_suffix('.partial')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for f in files:z.write(f)
  z.writestr('checksums.json',json.dumps(hashes,indent=2))
 with zipfile.ZipFile(tmp) as z:
  for n,h in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
 tmp.replace(dest)
 print('DONE',len(files),dest.stat().st_size,hashfile(dest),flush=True)
if __name__=='__main__':
 for _ in range(1440):
  if (r/'restore.json').is_file():break
  time.sleep(5)
 assert (r/'restore.json').is_file()
 time.sleep(3)
 check();pack()
