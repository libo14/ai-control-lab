from pathlib import Path as P
import zipfile,hashlib,json,shutil
def sha(f):
 with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
files=sorted(f for f in P('.').rglob('*') if f.is_file() and f.suffix in {'.json','.jsonl','.safetensors','.pt','.py','.md','.npz','.svg'} and f.name not in ['manifest.json','archives.json'])
assert len(list(P('scan').glob('b*.npz')))==32
assert len(list(P('scan').glob('patch*.npz')))==len(list(P('scan').glob('feedback*.npz')))==32
assert len([f for f in files if f.suffix=='.pt'])>=3
manifest={str(f):[f.stat().st_size,sha(f)] for f in files}
P('manifest.json').write_text(json.dumps(manifest,indent=1))
groups={'review':[],'scan':[],'models':[],'effects':[]}
for f in files:
 k='review'
 if f.suffix in ('.safetensors','.pt'):k='models'
 elif f.parent.name=='scan' and f.suffix=='.npz':k='scan' if f.name.startswith('b') else 'effects'
 groups[k].append(f)
groups['review'].append(P('manifest.json'))
result={}
for k,fs in groups.items():
 dest=P('../A10-R30-'+k+'.zip')
 if shutil.disk_usage('.').free<sum(f.stat().st_size for f in fs)+128*1024**2:
  print('insufficient room to duplicate',k);continue
 temp=dest.with_suffix('.part')
 with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for f in fs:z.write(f)
 with zipfile.ZipFile(temp) as z:assert z.testzip() is None
 temp.replace(dest)
 result[dest.name]=[dest.stat().st_size,sha(dest)]
 P('archives.json').write_text(json.dumps(result,indent=1))
 print(k,result[dest.name])
