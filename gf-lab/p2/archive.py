import zipfile,pathlib
with zipfile.ZipFile('../AMD-1216.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in pathlib.Path('.').glob('*'):
  if p.is_file() and p.suffix in ['.py','.csv','.json','.jsonl','.txt','.sha256','.log'] and p.name not in ['download.log','ram.log','meta.log','qmeta.log','manifest.log','deps.log','hub.log','sk.log','token.log']:z.write(p)
