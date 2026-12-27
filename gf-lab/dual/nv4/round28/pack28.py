from pathlib import Path as P
import hashlib,json,zipfile,sys
r=P(sys.argv[1])
assert (r/'summary.json').exists()
items=sorted([f for f in r.glob('*') if f.is_file() and f.suffix not in ('.part','.tmp')]+list(P('.').glob('*.py'))+[P('new28.json'),P('hardware.log'),P('ar28.json')])
if r.name=='q4':items.append(P('qhash.json'))
if r.name=='q2':items+=sorted(P('.').glob('*.npz'))
items.append(P('old28.json'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
manifest={f.as_posix():sha(f) for f in items}
out=P('../AMD28-'+r.name+'.zip')
temp=out.with_suffix('.partial')
with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for f in items:z.write(f,f.as_posix())
 z.writestr('sha256.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(temp) as z:
 for k,h in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
temp.replace(out);print(len(items),out.stat().st_size,sha(out))
