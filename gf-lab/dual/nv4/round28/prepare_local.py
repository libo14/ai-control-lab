import tempfile,zipfile,subprocess,sys,shutil,json,hashlib
from pathlib import Path
here=Path.cwd()
with tempfile.TemporaryDirectory(dir=here) as d:
 root=Path(d)/'data'
 with zipfile.ZipFile('AMD28-q2.zip') as z:
  assert z.testzip() is None
  z.extractall(root)
  for n,h in json.loads(z.read('sha256.json')).items():assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
 shutil.copy('compact28.py',root)
 subprocess.run([sys.executable,'compact28.py','q2'],cwd=root,check=True)
 shutil.copy(Path(d)/'Evidence28-q2.zip',here)
