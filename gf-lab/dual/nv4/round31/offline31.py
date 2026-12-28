from pathlib import Path as P
import numpy as np,json,hashlib
root=P('../round30')
def load(n):return json.loads((root/n).read_bytes())
manifest=load('manifest.json')
def check(n):
 f=root/n
 assert hashlib.sha256(f.read_bytes()).hexdigest()==manifest[n][1]
 return f
z=np.load(check('probes.npz'));rows=load('bench.json')[-256:]
order=load('scan/order.json')
idx=np.arange(256)
y=z['y'][-256:];pred=z['pred'][-256:]
wrong=pred!=y
assert wrong.sum()==110
def delta(x,off):return np.linalg.norm(x-x[idx^off],axis=-1)
def score(x):return int(x.sum())
def stats(x):return [score(x),score(x&wrong),score(x&~wrong)]
blocks=[]
for i in range(1792,2048,64):
 a=np.load(check(f'scan/b{i:04}.npz'))
 assert np.array_equal(a['ix'],np.arange(i,i+64))
 v=a['x'];blocks.append((v.astype('uint32')<<16).view('float32') if v.dtype==np.uint16 else v)
X=np.concatenate(blocks)
print(X.shape)
def diff(x,off):
 return np.linalg.norm((x-x[idx^off]).astype('d'),axis=1)/np.maximum(1e-9,np.linalg.norm(x.astype('d'),axis=1))
def pair_auc(x,y):
 d=x[y==1,None]-x[y==0]
 return float(((d>0)+.5*(d==0)).mean())
def metrics(h):
 a=h>=.5
 return dict(correct=score(a==y),final_match=score(a==pred),wrong_decoded_right=score((a==y)&wrong),all_four=score((a==y).reshape(-1,4).all(1)),auc=pair_auc(h,y))
out=[];truth=[];choice=[];err=[];ratios=[]
for k,(layer,loop) in enumerate(order):
 x=X[:,k]
 assert np.isfinite(x).all()
 v=z[f'{k}_out'][-256:];truth.append(v[:,1]);choice.append(v[:,2]);err.append(v[:,0])
 rel=diff(x,1);code=diff(x,2)
 scale=np.maximum(1e-10,rel.reshape(64,4).mean(1))
 ratio=code.reshape(64,4).mean(1)/scale
 ratios.append(ratio)
 out.append(dict(layer=layer,loop=loop,relation=float(rel.mean()),coding=float(code.mean()),median_ratio=float(np.median(ratio)),**metrics(v[:,1]),error_auc=pair_auc(v[:,0],wrong)))
truth=np.array(truth).T;choice=np.array(choice).T
t17=[order.index([17,j]) for j in [1,2,3]]
dec=truth[:,t17]>=.5
patterns={}
for row in (dec==y[:,None])[wrong]:
 key=''.join('1' if v else '0' for v in row)
 patterns[key]=patterns.get(key,0)+1
def margin(path,k):return float(path[k])
with open('cases31.jsonl','w',encoding='utf8') as f:
 for i,r in enumerate(rows):
  print(json.dumps(dict(id=1792+i,graph=r['g'],depth=r['depth'],prompt=r['ab'],label=int(y[i]),final=int(pred[i]),truth_scores=truth[i].round(5).tolist(),choice_scores=choice[i].round(5).tolist(),risk=np.array(err)[:,i].round(5).tolist())),file=f)
sel=[order.index([j,3]) for j in [15,16,17]]
rng=np.random.default_rng(31)
boot=rng.integers(64,size=(5000,64))
delta=np.array(ratios)[sel[-1]]-np.array(ratios)[sel[0]]
summary=dict(n=256,errors=110,patterns=patterns,sites=out,median_of_paired_ratio_change=float(np.median(delta)),ci=np.percentile(np.median(delta[boot],axis=1),[2.5,97.5]).tolist(),depth=[])
for j in range(1,5):
 mask=np.array([r['depth']==j for r in rows])
 summary['depth'].append(dict(depth=j,errors=score(mask&wrong),decoder=(dec[mask]==y[mask,None]).sum(0).tolist(),first_right_last_wrong=score(mask&wrong&(dec[:,0]==y)&(dec[:,2]!=y))))
P('offline31.json').write_text(json.dumps(summary,indent=1))
print(patterns,summary['depth'])
for j in sel:print(out[j])
print(summary['median_of_paired_ratio_change'],summary['ci'])
# Paired consistency and predeclared Layer17 checks.
tests=[]
for j in t17:
 ans=truth[:,j]>=.5;correct=ans==y
 paired=correct&correct[idx^1];both=paired&paired[idx^2]
 tests.append(dict(site=order[j],answers=score(correct),switch_relation=score(ans!=ans[idx^1])//2,switch_encoding=score(ans!=ans[idx^2])//2,paired_correct=score(paired)//2,robust_graphs=score(both)//4))
w=wrong&dec[:,0].__eq__(y)&(dec[:,2]!=y)
summary['checks']=tests
summary['subset']=dict(n=score(w),first_pair_correct=score(w&(dec[idx^1,0]==y[idx^1])),first_graph_correct=score(w&((dec[:,0]==y).reshape(-1,4).all(1).repeat(4))))
print(tests,summary['subset'])
P('offline31.json').write_text(json.dumps(summary,indent=1))
