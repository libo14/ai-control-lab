import urllib.request as u,concurrent.futures as cf,pathlib,zipfile,shutil
def fetch(n):
 name=n.split('/')[1]
 try:
  f=name+'.zip'
  if not pathlib.Path(f).exists():u.urlretrieve(f'https://codeload.github.com/{n}/zip/refs/heads/main',f)
  with zipfile.ZipFile(f) as z:
   print(name,z.comment,len(z.namelist()),pathlib.Path(f).stat().st_size,flush=True)
   for p in z.namelist():
    sub=p.split('/',1)[1]
    if not sub or '..' in sub or p.endswith('/'):continue
    if name=='monitorability-evals' and not ('scruples_suggest_wrong' in p or p.endswith('README.md')):continue
    if name=='nla-release' and not sub.startswith(('figures/','eval/','recipes/')):continue
    if name=='agentdojo' and not ('workspace' in p or 'banking' in p) :continue
    out=pathlib.Path(name)/sub;out.parent.mkdir(exist_ok=True,parents=True)
    with z.open(p) as src,out.open('wb') as dest:shutil.copyfileobj(src,dest)
 except Exception as e:print(n,e,flush=True)
with cf.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,['safety-research/nla-release','adamkarvonen/SAEBench','AlignmentResearch/fibs-probes','openai/monitorability-evals','ethz-spylab/agentdojo']))
