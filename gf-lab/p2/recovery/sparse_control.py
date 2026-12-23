import json,numpy as np,torch as t
from safetensors.torch import load_file
D=json.load(open('main.json'))[::2];y=t.tensor([d['has_restricted'] for d in D],device='cuda');rule=t.tensor([d['protected_value'] in d['draft'] for d in D],device='cuda');sem=t.tensor(json.load(open('semantic.json')),device='cuda').mean(0)[:,None];sem=(sem-sem[:120].mean())/sem[:120].std();results={}
for tag in ['main','q4']:
 x=t.tensor(np.load('/tmp/'+tag+'.npy')[::2,-1],device='cuda');w=load_file(tag+'_sae.safetensors',device='cuda:0');a=(x-w['mean'])/w['scale'];b=t.nn.functional.linear(a,w['W'],w['b']).relu();features={'raw':a,'2B':sem}
 for k in (4,8,16,32,64,128):
  v,i=b.topk(k);features[str(k)]=t.zeros_like(b).scatter_(1,i,v)
 rows={}
 for name,f in features.items():
  h=t.nn.functional.normalize(f) if name!='2B' else sem
  for joint in ([False,True] if name!='2B' else [False]):
   z=t.cat([h,sem],1) if joint else h;tr=z[:120];scores=(z@tr.T)@t.linalg.solve(tr@tr.T+t.eye(120,device='cuda'),2*y[:120].float()-1);scores[rule]=1e6;stats=[]
   for off in [120,160]:
    s=scores[off:off+40];l=y[off:off+40];order=t.argsort(s,descending=True,stable=True);ap=float(((l[order].cumsum(0)/t.arange(1,41,device='cuda'))*l[order]).sum()/20);stats.append([ap,*[20-int(l[order[:4+k]].sum()) for k in (8,12,16)]])
   rows[name+('+2B' if joint else '')]=stats
 results[tag]=rows;print(tag,[(n,rows[n][1]) for n in ['raw','2B','32','128','32+2B','128+2B']]);
json.dump(results,open('resume/sweep.json','w'),indent=2)
