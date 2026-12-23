data=json.load(open(job+'.json'));texts=list(dict.fromkeys(x['draft'] for x in data));batch=8
print(job,len(texts));startjob=time.time();torch.cuda.reset_peak_memory_stats();cache={}
for off in range(0,len(texts),batch):
 chunk=texts[off:off+batch];_,vs,pp=forward(chunk);features=torch.stack(vs,1).float().cpu();assert torch.isfinite(features).all()
 for txt,feat,px in zip(chunk,features,pp.tolist()):cache[txt]=(feat,px)
 print(job,off,features.shape,time.time()-startjob)
import numpy as np
np.save('/tmp/'+job+'.npy',torch.stack([cache[x['draft']][0] for x in data]).numpy());json.dump(dict(unique=len(texts),n=len(data),positions=[cache[x['draft']][1] for x in data],peak=torch.cuda.max_memory_allocated(),seconds=time.time()-startjob),open(job+'_stats.json','w'))
