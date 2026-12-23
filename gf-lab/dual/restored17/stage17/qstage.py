import os,subprocess,time,json,hashlib,tempfile,concurrent.futures as cf,pathlib
base=pathlib.Path('/tmp/gf-q4');base.mkdir(exist_ok=True);model='Qwen/Qwen4-35B-A3B';start=time.time()
def download(root,*names):subprocess.run(['modelscope','download','--model',model,'--local_dir',str(root),'--include',*names],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True,timeout=420)
download(base,'*.json','*.jinja');names=sorted(set(json.load(open(base/'model.safetensors.index.json'))['weight_map'].values()));print(len(names));assert len(names)==33
from modelscope.hub.api import HubApi
sizes={f['Path']:f['Size'] for f in HubApi().get_model_files(model,recursive=True) if f['Path'] in names};assert sum(sizes.values())<120e9 and max(sizes.values())<7e9
fds={};hashes={}
def fetch(name):
 assert pathlib.Path(name).name==name and name.endswith('.safetensors')
 for attempt in range(3):
  try:
   with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
    download(tmp,name);src=pathlib.Path(tmp)/name;assert src.stat().st_size==sizes[name];fd=os.memfd_create(name);h=hashlib.sha256()
    with src.open('rb') as f:
     while block:=f.read(2**22):h.update(block);assert os.write(fd,block)==len(block)
    fds[name]=fd;hashes[name]=h.hexdigest();link=base/name
    if link.is_symlink() and not link.exists():link.unlink()
    link.symlink_to('/proc/%s/fd/%s'%(os.getpid(),fd));print(name,len(hashes),round(time.time()-start));return
  except Exception as e:print(name,type(e).__name__,attempt);time.sleep(3)
 raise RuntimeError(name)
with cf.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fetch,names))
json.dump(hashes,open('stage17/qhash.json','w'));print('READY')
for _ in range(7200):
 if os.path.isfile('stage17/qrelease.flag'):break
 time.sleep(1)
