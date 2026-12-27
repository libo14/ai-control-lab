from pathlib import Path
import hashlib,json,zipfile,sys
for tag in sys.argv[1:]:
 p=Path('AMD28-'+tag+'.zip')
 if not p.exists():
  sources=sorted((Path.home()/'Downloads').glob('Backup28-'+tag+'-?.part'))
  assert len(sources)=={'history':6,'q2':5,'ink':3}[tag],sources
  part=p.with_suffix('.partial')
  with part.open('wb') as out:
   for src in sources:out.write(src.read_bytes())
 else:part=p
 with zipfile.ZipFile(part) as z:
  assert z.testzip() is None
  key='history.json' if tag=='history' else 'sha256.json'
  entries=json.loads(z.read(key))
  assert sorted(z.namelist())==sorted([*entries,key])
  for name,h in entries.items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
  digest=hashlib.sha256(part.read_bytes()).hexdigest()
  with zipfile.ZipFile('AMD28-summary.zip') as s:
   if tag=='q2':assert digest==s.read('pack28.log').decode().split()[-1]
   elif tag=='ink':assert digest=='0eb074aff5a90381c2f929c743e12ef79c588626eb270842408d2fc64709a28a'
   else:assert json.loads(s.read('history.json'))==entries
 print(tag,len(entries),digest)
 if not p.exists():part.replace(p)

