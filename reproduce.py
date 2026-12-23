"""Recompute the public results in an isolated scratch directory."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O so experiment assertions stay active")
def read(f):
    return json.loads(f.read_bytes())
def compare(a,b,label):
    if isinstance(a,dict):
        assert a.keys()==b.keys(), label
        for k in a:
            compare(a[k],b[k],label+"."+k)
    elif isinstance(a,list):
        assert len(a)==len(b), label
        for i,(v,w) in enumerate(zip(a,b)):
            compare(v,w,label+str(i))
    elif isinstance(a,float):
        assert math.isclose(a,b,abs_tol=1e-5,rel_tol=1e-5),(label,a,b)
    else:
        assert a==b,(label,a,b)
def run(folder,file):
    proc=subprocess.run([sys.executable,"-X","utf8",file],cwd=folder,
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),stdout=subprocess.PIPE)
    if proc.returncode:
        print(proc.stdout.decode("utf8",errors="replace"))
        proc.check_returncode()
    print("OK",folder.name,file)
def check_files():
    manifest=read(root/"results"/"files.json")
    for name,entry in manifest.items():
        f=root/name
        assert f.stat().st_size==entry["bytes"],name
        with f.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==entry["sha256"],name
    print("SHA-256 OK",len(manifest))
if __name__=="__main__":
    check_files()
    source=root/"gf-lab"/"dual"
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)/"dual"
        shutil.copytree(source,d,ignore=shutil.ignore_patterns("*.safetensors","__pycache__"))
        run(d,"measure17.py")
        for k,r in read(d/"scores17.json").items():
            for key in ("av","clean","hint","switched"):
                compare(r[key],read(source/"scores17.json")[k][key],k+" "+key)
        run(d/"lab19","audit.py")
        compare(read(d/"lab19/audit.json"),read(source/"lab19/audit.json"),"grpo")
        nv=d/"nv4"
        run(nv,"bench.py")
        compare(read(nv/"scores.json"),read(source/"nv4/scores.json"),"7B")
        run(nv,"verify.py")
        run(nv/"batch23","audit.py")
        compare(read(nv/"batch23/metrics.json"),read(source/"nv4/batch23/metrics.json"),"A10")
        run(nv/"batch23","report.py")
        r=read(nv/"batch23/metrics.json")
        print("Answer Hints",r["hint"])
        print("Approval",r["safe"])
        print("All checks passed")
