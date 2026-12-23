import hashlib,json,pathlib
files=json.load(open('SHA256.json'))
for name,h in files.items():
 if hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()!=h:raise SystemExit('FAILED '+name)
print('OK',len(files))
