from pathlib import Path as P
from verify29 import sha
import json,hashlib,zipfile,sys,shutil
expected=sys.argv[1];count=int(sys.argv[2])
dst=P('A10-029-full.zip')
if not dst.exists():
 tmp=dst.with_suffix('.partial')
 with tmp.open('wb') as out:
  for i in range(count):
   with (P.home()/'Downloads'/f'A10-029-z{i:02}.part').open('rb') as f:shutil.copyfileobj(f,out)
 assert sha(tmp)==expected
 tmp.replace(dst)
assert sha(dst)==expected
with zipfile.ZipFile(dst) as z:
 assert z.testzip() is None
 catalog=json.loads(z.read('files29.json'))
 for name,(size,h) in catalog.items():
  assert z.getinfo(name).file_size==size and hashlib.sha256(z.read(name)).hexdigest()==h
 print('verified',len(catalog),expected)
 P('verified29.json').write_text(json.dumps(dict(name=dst.name,sha256=expected,members=len(catalog),bytes=dst.stat().st_size),indent=2))
