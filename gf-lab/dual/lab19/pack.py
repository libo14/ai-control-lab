import hashlib,json,zipfile,sys,re
from pathlib import Path
root=Path('.')
target=Path('../AMD-NLA-19-Resume.zip')
binary=['h21.npy','community_recon.npy','7b-sae19.npz','recon0.npy','recon600.npy']
files=['report.py','review.py','sae19.py','audit.py','bench.py','tf.py','cap21.py','community.py','run_community.py','multi.py','auxiliary.py','free.py','fresh.py','official.py','preflight.py','pack.py','download.py','RESUME.md','AMD-NLA.html','av_source.json','ar_source.json','pairs21.json','audit.json','review.json','scores.json','sae19.json','community.json','community_score.json','mini-fresh.log','q4-fresh.log','texts600.json','texts0.json','score600.json','score0.json','verify.json','download.log','preflight.log','av.log','ar.log','queue.log']+binary
def sha(b):return hashlib.sha256(b).hexdigest()
for d in ['1729','1730','1731','aux1729','aux1730','aux1731','free']:
 files.extend(str(f) for f in sorted(Path(d).iterdir()) if f.is_file())
manifest={}
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for path in files+['../Dual17-mini.zip','../Dual17-q4.zip','../../bench/balanced.json']:
  f=Path(path)
  if not f.exists() and '--partial' in sys.argv:continue
  name='lab19/'+f.as_posix() if '..' not in f.parts else f.name
  z.write(f,name);manifest[name]=sha(f.read_bytes())
 z.writestr('manifest.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(target) as z:
 for path,dig in json.loads(z.read('manifest.json')).items():assert sha(z.read(path))==dig
target.with_suffix('.sha256').write_text(sha(target.read_bytes())+'  '+target.name+'\n')
print(target,len(manifest),target.stat().st_size,sha(target.read_bytes()))
