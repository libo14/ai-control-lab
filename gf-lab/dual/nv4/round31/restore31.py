import zipfile,hashlib,sys,json
from pathlib import Path as P
raw=P.home()/'Downloads'
f=P('A10-R31.zip')
if not f.exists():
 d=raw/f.name
 data=d.read_bytes() if d.exists() else b''.join(x.read_bytes() for x in sorted(raw.glob('A10-R31-*.part')))
 assert hashlib.sha256(data).hexdigest()==sys.argv[1]
 f.write_bytes(data)
assert hashlib.sha256(f.read_bytes()).hexdigest()==sys.argv[1]
with zipfile.ZipFile(f) as z:
 assert z.testzip() is None
 m=json.loads(z.read('manifest.json'))
 assert set(z.namelist())==set(m)|{'manifest.json'}
 for n,(size,h) in m.items():
  a=z.read(n)
  assert len(a)==size and hashlib.sha256(a).hexdigest()==h and (P('cloud')/n).resolve().is_relative_to(P('cloud').resolve())
 z.extractall('cloud')
 print('verified',len(m))
