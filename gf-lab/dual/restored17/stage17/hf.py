import requests,hashlib,os,time,pathlib,concurrent.futures
p=pathlib.Path('/tmp/ink');p.mkdir(exist_ok=True);os.chdir(p)
base='https://hf-mirror.com/thinkingmachines/Inkling-2-Mini-Base/resolve/'
def fetch(name):
 for rev in ['b733a3f3232b24bf3f8015d80ca16705d972d40a','main','main']:
  try:
   h=hashlib.sha256();tmp=pathlib.Path(name+'.part')
   with requests.get(base+rev+'/'+name,timeout=55,stream=True) as r:
    print(name,r.status_code);r.raise_for_status()
    with tmp.open('wb') as f:
     for b in r.iter_content(2**20):
      f.write(b);h.update(b)
      if f.tell()%(512*2**20)==0:print(name,f.tell())
   if name.endswith('safetensors'):assert h.hexdigest()=='7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0'
   else:__import__('json').load(tmp.open())
   tmp.rename(name);print('done',name);return
  except Exception as e:print(name,type(e).__name__);time.sleep(2)
 raise ValueError(name)
with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(fetch,['model-00001-of-00001.safetensors','tokenizer.json','config.json','tokenizer_config.json','generation_config.json','model.safetensors.index.json','hf_quant_config.json','special_tokens_map.json','processor_config.json']))
print('READY')