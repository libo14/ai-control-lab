import urllib.request as u,concurrent.futures as cf,pathlib
def fetch(n):
 for branch in ['main','master']:
  url=f'https://raw.githubusercontent.com/{n}/{branch}/README.md'
  try:
   s=u.urlopen(url,timeout=12).read();pathlib.Path(n.split('/')[1]+'.md').write_bytes(s);print(n,branch,len(s));break
  except Exception as e:print(n,branch,e)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,['mbazzani/nla-release','adamkarvonen/SAEBench','AlignmentResearch/fibs-probes','openai/monitorability-evals','SALT-NLP/PrivacyLens','ethz-spylab/agentdojo']))
