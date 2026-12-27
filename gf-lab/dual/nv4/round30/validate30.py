from pathlib import Path as P
import json,zipfile,hashlib
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=json.loads(P('archives.json').read_bytes())
files={}
for name,(size,sha) in manifest.items():
 p=P(name)
 if not p.exists():
  download=P.home()/'Downloads'/name
  assert download.stat().st_size==size and digest(download)==sha
  import shutil
  shutil.copyfile(download,p)
 assert p.stat().st_size==size and digest(p)==sha
 with zipfile.ZipFile(p) as z:
  for f in z.namelist():
   assert f not in files and (P.cwd()/f).resolve().is_relative_to(P.cwd())
   b=z.read(f)
   if f!='manifest.json':files[f]=[len(b),hashlib.sha256(b).hexdigest()]
   if f.endswith('.py') and P(f).exists():assert P(f).read_text('utf8')==b.decode().replace('\r\n','\n'),f
   else:z.extract(f)
 print(name,'verified')
assert len(manifest)==4 and files==json.loads(P('manifest.json').read_bytes())
print('verified',len(files),'members')
P('SHA256SUMS.txt').write_bytes(''.join(sha+'  '+name+'\n' for name,(size,sha) in manifest.items()).encode())
