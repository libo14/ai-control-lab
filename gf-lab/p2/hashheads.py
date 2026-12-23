import hashlib,json,glob,os
rows=[]
for name in sorted(glob.glob('*.safetensors')):
 with open(name,'rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 rows.append(dict(path=os.path.abspath(name),bytes=os.stat(name).st_size,sha256=h))
assert len(rows)==8;json.dump(rows,open('heads.json','w'),indent=2);print('verified',len(rows))
