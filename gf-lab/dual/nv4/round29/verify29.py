from pathlib import Path as P
import hashlib,zipfile,json,sys
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def unpack(name,digest):
 f=P('A10-029-'+name+'.zip')
 if not f.exists():
  src=P.home()/'Downloads'/f.name
  assert sha(src)==digest
  f.write_bytes(src.read_bytes())
 assert sha(f)==digest
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None
  for n in z.namelist():
   path=P(n)
   assert path.resolve().is_relative_to(P.cwd())
   if path.suffix=='.py':
    assert path.read_text(encoding='utf8').strip()==z.read(n).decode().strip()
   else:z.extract(n)
 print(name,sha(f))
if __name__=='__main__':
 for k in range(1,len(sys.argv),2):unpack(sys.argv[k],sys.argv[k+1])
 if P('files29.json').exists():
  m=json.loads(P('files29.json').read_bytes())
  for n,(_,h) in m.items():
   if P(n).exists():assert sha(P(n))==h
  print('local entries',sum(P(n).exists() for n in m),'of',len(m))
