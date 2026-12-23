import concurrent.futures as cf, urllib.request as u, json,pathlib
def grab(item):
 n,p=item
 try:
  data=u.urlopen('https://huggingface.co/datasets/'+p,timeout=30).read(8000000)
  pathlib.Path(n).write_bytes(data);print(n,len(data),flush=True)
 except Exception as e:print(n,e,flush=True)
with cf.ThreadPoolExecutor(6) as pool:list(pool.map(grab,[('fabrication.jsonl','marco-bazzani/concealed-fabrication-agentic/resolve/main/data/examples.jsonl'),('fibs-card.md','AlignmentResearch/fibs-v1/raw/main/README.md')]+[(s+'.parquet','AlignmentResearch/fibs-v1/resolve/main/data/'+s+'-00000-of-00001.parquet') for s in ['honest_honest','honest_deceptive','deceptive_honest','deceptive_deceptive']]))
