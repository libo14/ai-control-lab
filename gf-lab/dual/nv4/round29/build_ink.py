from pathlib import Path as P
src=P('../round28/inject28_final26.py').read_text(encoding='utf8')
loader=P('../round27/Ink27.py').read_text(encoding='utf8')
extra=loader[loader.index('import threading'):loader.index('import numpy as np')]
s=src[:src.index('opts={}')]+'from pathlib import Path\n'+extra+src[src.index('net=m.model if'):]
s=s.replace('mode=opts','mode="A10-cpu-experts"').replace("parent=P(tag)","parent=P('/mnt/workspace/AMD28')/tag").replace("('hf','torch','mx','samples','config','ids')","('hf','mx','samples','config','ids')").replace("import sys,os","import sys,os")
s=s.replace("tag=sys.argv[1]","tag='ink'").replace("old=json", "old=json")
s=s[:s.index("sources={'baseline'")]+'''
for i in range(0,96,8):
 f=root/f'base{i:02}.npz'
 if not f.exists():
  v=batch(list(range(576+i,584+i)))
  save(f,**v);print('base',i,time.ctime())
if sys.argv[1]=='load':sys.exit(0)
local=np.concatenate([np.load(f)['x'] for f in sorted(root.glob('base*.npz'))])
for i in range(0,96,8):
 f=root/f'loop{i:02}.npz'
 if f.exists():continue
 ix=list(range(576+i,584+i))
 values={}
 for j in range(3):
  for arm,off in [('sham',0),('relation',1),('code',2)]:
   donor=t.tensor(local[np.arange(i,i+8)^off,j],device='cuda')
   values[arm+str(j)]=batch(ix,patch=(j,lambda h: donor.to(h.dtype)))['a']
 save(f,**values);print('loop',i,time.ctime())
''' +s[s.index("sources={'baseline'"):]
s=s.replace("'identity':states[:,-1]","'identity':local[:,-1],'amd_state':states[:,-1]").replace("],states[:,-1])","],local[:,-1])")
s=s.replace("out[k]=batch(ix,patch=arg)['a']","out[k]=np.load(root/f'base{i:02}.npz')['a'] if k=='baseline' else batch(ix,patch=arg)['a']")
compile(s,'ink29.py','exec')
P('ink29.py').write_bytes(s.encode())
