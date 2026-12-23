import urllib.request as u,concurrent.futures as cf,pathlib
def get(p):
 n,url=p
 try:
  with u.urlopen(url,timeout=20) as r: data=r.read(35000000)
  pathlib.Path(n).write_bytes(data); print(n,len(data),flush=True)
 except Exception as e:print(n,e,flush=True)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(get,[(n,base+url) for base in ['https://huggingface.co/','https://hf-mirror.com/'] for n,url in [('hints.parquet','datasets/marco-bazzani/answer-hints/resolve/6e414b4b293e3dfc5684aa9af38b4452f7e27ff6/answer_hints.parquet'),('fibs.json','api/datasets/AlignmentResearch/fibs-v1'),('fab.json','api/datasets/marco-bazzani/concealed-fabrication-agentic')]]))
