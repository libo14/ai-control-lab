from modelscope.hub.api import HubApi;import json; files=HubApi().get_model_files("Qwen/Qwen4-35B-A3B",recursive=True);
import os,requests,time,hashlib,concurrent.futures as cf
folder='/tmp/q4/';need=set(json.load(open(folder+'model.safetensors.index.json'))['weight_map'].values());sizes={f['Path']:f['Size'] for f in files if f['Path'] in need};print(len(need),sum(sizes.values()));assert len(sizes)==len(need) and sum(sizes.values())<130e9
start=time.time()
def fetch(name):
 assert os.path.basename(name)==name and name.endswith('.safetensors')
 fd=os.memfd_create(name);url='https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/'+name
 for retry in range(4):
  try:
   with requests.get(url,stream=True,timeout=70) as response:
    print(name,response.status_code);response.raise_for_status();h=hashlib.sha256();os.lseek(fd,0,0)
    for block in response.iter_content(2**20):
     assert os.write(fd,block)==len(block);h.update(block)
    assert os.lseek(fd,0,1)==sizes[name];link=folder+name
    if os.path.islink(link) and not os.path.exists(link):os.unlink(link)
    os.symlink('/proc/%s/fd/%s'%(os.getpid(),fd),link);print('ok',name,round(time.time()-start));return h.hexdigest()
  except Exception as e:print(name,type(e).__name__);time.sleep(2)
 raise RuntimeError(name)
with cf.ThreadPoolExecutor(max_workers=4) as pool:
 tasks={n:pool.submit(fetch,n) for n in sorted(need)};hashes={n:v.result() for n,v in tasks.items()}
json.dump(hashes,open('qhash.json','w'));print('ready')
for i in range(6000):
 if os.path.isfile('qrelease.flag'):break
 time.sleep(1)
