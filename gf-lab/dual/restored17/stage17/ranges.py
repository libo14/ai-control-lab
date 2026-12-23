import requests,os,concurrent.futures,hashlib,pathlib,time
os.chdir('/tmp/ink');f=pathlib.Path('model-00001-of-00001.safetensors');tmp=pathlib.Path(str(f)+'.part');url='https://hf-mirror.com/thinkingmachines/Inkling-2-Mini-Base/resolve/b733a3f3232b24bf3f8015d80ca16705d972d40a/'+str(f);size=19526019168;step=64*1024**2
fd=os.open(tmp,os.O_RDWR);start=tmp.stat().st_size;print('start',start);done=[]
def load(i):
 j=min(size,i+step);k=i
 for turn in range(10):
  try:
   with requests.get(url,headers={'Range':f'bytes={k}-{j-1}'},stream=True,timeout=35) as r:
    assert r.status_code==206 and r.headers['Content-Range']==f'bytes {k}-{j-1}/{size}',r.status_code
    for block in r.iter_content(1024**2):
     assert k+len(block)<=j and os.pwrite(fd,block,k)==len(block);k+=len(block)
    assert k==j;done.append(i);print(len(done),k);return
  except Exception as e:print(i,type(e).__name__,str(e)[:15]);time.sleep(2)
 raise RuntimeError(i)
with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(load,range(start,size,step)))
os.close(fd)
with tmp.open('rb') as b:assert hashlib.file_digest(b,'sha256').hexdigest()=='7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0'
tmp.rename(f);print('READY')