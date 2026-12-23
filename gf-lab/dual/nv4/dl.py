from pathlib import Path
import hashlib,requests,os,concurrent.futures as cf,time,json
from itertools import zip_longest
def download(job):
 f,o,end,url=job
 part=Path(str(f)+'.'+str(o))
 if part.exists() and part.stat().st_size==end-o:return 0
 for i in range(3):
  try:
   r=requests.get(url,headers={'Range':f'bytes={o}-{end-1}'},timeout=(8,40),stream=True)
   assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {o}-{end-1}/'),r.status_code
   data=r.content;assert len(data)==end-o
   part.write_bytes(data)
   return len(data)
  except Exception as e:
   if not i:print('retry',f.name,o,type(e).__name__,str(e)[:12])
   time.sleep(2)
 print('FAILED',f,o)
 return 0
jobs=[];files=[]
for tag in ['av','ar']:
 dest=Path('lab19')/tag;dest.mkdir(exist_ok=True)
 for s in sorted(Path('weights',tag).glob('.*ranges.json')):
  d=json.loads(s.read_text());f=dest/s.name[1:-12];size=d['size'];url='https://hf-mirror.com/kitft/nla-qwen2.5-7b-L20-'+tag+'/resolve/main/'+f.name
  if f.exists() and hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==d['sha256']:continue
  batch=[(f,o,min(size,o+8388608),url) for o in range(0,size,8388608)]
  jobs.append(batch);files.append((f,d,batch))
t=time.time()
with cf.ThreadPoolExecutor(10) as pool:
 fut=[pool.submit(download,j) for row in zip_longest(*jobs) for j in row if j]
 total=0
 for i,res in enumerate(cf.as_completed(fut)):
  total+=res.result()
  if i%25==0:print(i,len(fut),total//1048576,round(time.time()-t))
for f,d,batch in files:
 if not all(Path(str(f)+'.'+str(o)).exists() for _,o,_,_ in batch):continue
 temp=Path('/tmp/nv4')/f;temp.parent.mkdir(exist_ok=True)
 with temp.open('wb') as out:
  for _,o,_,_ in batch:out.write(Path(str(f)+'.'+str(o)).read_bytes())
 assert hashlib.file_digest(temp.open('rb'),'sha256').hexdigest()==d['sha256']
 temp.rename(temp.with_suffix('.verified'));f.symlink_to(temp.with_suffix('.verified'));print('VERIFIED',f)
print('END')