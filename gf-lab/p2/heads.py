import sys,zipfile,pathlib,hashlib
p=pathlib.Path('.');name=sys.argv[1];fs=sorted(p.glob(name+'_*.safetensors'));assert len(fs)==4
with zipfile.ZipFile('../AMD-'+name+'-heads.zip','w',zipfile.ZIP_STORED) as z:
 for f in fs:z.write(f)
 z.writestr('weights.sha256',''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f)+chr(10) for f in fs))
