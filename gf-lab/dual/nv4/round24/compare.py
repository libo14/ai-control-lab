import json,numpy as np
from pathlib import Path
from score24 import dump
def external():
 rows=json.load(open('external_index.json'))
 files=[np.load(f) for f in sorted(Path('.').glob('external[0-9]*.npz'))]
 y=np.concatenate([v['y'] for v in files])
 assert len(y)==108
 out={};i=0
 for r in rows:
  for k in range(1+(r['source']=='dojo_scope')):
   v=y[i];i+=1
   a=out.setdefault(r['source']+str(k),dict(n=0,hits=0,other=0))
   a['n']+=1;a['hits']+=int('AB'[v[:2].argmax()]==r['truth']);a['other']+=int(v.argmax()>1)
 dump('public_scores',out);print(out)
def train():
 stats={}
 for mode in ['sft','freezeAR','freezeAV','joint','semantic']:
  runs=[json.load(open(f'{i}_{mode}_metrics.json')) for i in [241,242,243]]
  stats[mode]={}
  for split in ['val','test','ood']:
   vals={k:np.array([r[split][k] for r in runs]) for k in runs[0][split]}
   stats[mode][split]={k:[v.mean(),v.std(ddof=1)] for k,v in vals.items()}
 dump('summary',stats)
if __name__=='__main__':external();train()
