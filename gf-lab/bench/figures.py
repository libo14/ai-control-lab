import re,os,subprocess,sys,json,hashlib,concurrent.futures,pathlib
P=pathlib.Path;root=P.cwd();fig=root/'nla-release/figures';os.chdir(fig);build=fig/'build';build.mkdir(exist_ok=True)
os.environ.update(NLA_EXP=str(fig/'work'),NLA_FIG_OUT=str(build),MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'.mpl'),PYTHONPATH=str(root/sys.argv[1]),PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1')
sh=P('make_figures.sh').read_text();calls=[]
for line in sh.splitlines():
 if not line.strip().startswith('$PY '):continue
 for v in (re.search('for v in (.*?);',sh)[1].split() if '$v' in line else ['']):calls.append(line.strip()[4:].replace('$v',v).split())
def run(args):
 p=subprocess.run([sys.executable]+args,cwd='scripts',capture_output=True)
 (build/('_'.join(args)+'.log')).write_bytes(p.stdout+p.stderr);print(args[0],p.returncode,p.stderr[-200:] if p.returncode else '',flush=True);return p.returncode
with concurrent.futures.ThreadPoolExecutor(3) as pool:codes=list(pool.map(run,calls))
receipt={x.name:((build/x.name).exists() and x.read_bytes()==(build/x.name).read_bytes()) for x in P('receipts').glob('*.json')}
figs={s:(build/(s+'.pdf')).is_file() for s in re.search('FIGS="([^"]+)"',sh)[1].split()}
res=dict(receipts=receipt,figures=figs,status=codes);print(res);(root/'receipt.json').write_text(json.dumps(res,indent=2))
assert all(figs.values()) and not any(codes)

