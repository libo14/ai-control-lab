from pathlib import Path as P
s=P('../round30/collect.py').read_text('utf8').split('def scan(ix):')[0]
s=s.replace("root=P('scan')","root=P('results')").replace("dump('spec',info)","""prev=P('../A10Round30')
oldspec=json.loads((prev/'scan/spec.json').read_bytes())
for k in ('hf','config','samples','mx','ids'):assert oldspec[k]==info[k],k
dump('spec',info)""")
s+="""
from design31 import design
plan=design()
dump('design',plan)
print('MODULES',str(net.layers[17])[:2000])
for name in ['layer31','heads31','components31','router31','lens31']:
 f=P(name+'.py')
 for _ in range(900):
  if f.exists():break
  time.sleep(4)
 if not f.exists():raise RuntimeError(name+' pending')
 print('BEGIN',name,time.ctime())
 namespace=dict(globals())
 exec(compile(f.read_text(),str(f),'exec'),namespace)
 del namespace
 import gc
 gc.collect();t.cuda.empty_cache()
 print('END',name,time.ctime())
"""
P('run31.py').write_bytes(s.encode())
