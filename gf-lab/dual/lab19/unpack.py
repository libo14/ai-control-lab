import zipfile,pathlib
z=zipfile.ZipFile('A19-control.zip')
for name in z.namelist():
 if not name.endswith('/'):
  p=pathlib.Path(name if name!='aux.py' else 'auxiliary.py')
  assert '..' not in p.parts and not p.is_absolute()
  p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(name))
