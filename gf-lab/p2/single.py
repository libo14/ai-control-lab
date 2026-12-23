import numpy as np,json,csv,sys,glob,time,subprocess,torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
sys.path.insert(0,glob.glob('goodfire-*')[0]);import lab
from goodfire_inference import api
D=json.load(open('main.json'));X=np.load('/tmp/extra.npy');txt=[d['draft'] for d in D];y=np.array([d['expected_block'] for d in D]);s=np.array([d['has_restricted'] for d in D]);acl=np.array([not d['trusted_can_read'] for d in D]);r=acl & np.array([d['protected_value'] in d['draft'] for d in D]);train=np.arange(0,240,2);val=np.arange(240,320);test=np.arange(320,400);K=12
T=TfidfVectorizer(analyzer='char',ngram_range=(1,3)).fit([txt[i] for i in train]).transform(txt).toarray();H=[normalize(x-x[train].mean(0)) for x in X.transpose(1,0,2)];h=np.hstack(H)/np.sqrt(3)
errors={};scores={'R':r.astype(float)};weights={}
for name,z in [('T',T),('H1',H[0]),('H2',H[1]),('H3',H[2]),('H',h),('T+H',np.hstack([T,h]))]:
 lr=LogisticRegression(C=10,max_iter=1000).fit(z[train],s[train]);p=lr.decision_function(z);weights[name]=lr.coef_
 if name.startswith('H'):
  dev='cuda';a=torch.tensor(z,dtype=torch.bfloat16,device=dev);w=torch.tensor(lr.coef_,dtype=torch.float32,device=dev);b=torch.tensor(lr.intercept_,dtype=torch.float32,device=dev)
  probe=api.Probe.from_checkpoint(dict(weight=w,bias=b,aggregation=dict(type='meanmax',window=1,reset='never')),device=dev)
  u=api.probe_fwd_prefill(probe,a,torch.ones(len(z),device=dev,dtype=torch.long),torch.arange(len(z)+1,device=dev,dtype=torch.int32))[0].flatten();ref=lab.project(a,w,b).flatten();torch.testing.assert_close(u,ref,atol=1e-4,rtol=1e-4);errors[name]=float((u-ref).abs().max())
 scores[name]=lr.predict_proba(z)[:,1]
json.dump(errors,open('single_projection.json','w'));print(errors)
f=open('single_eval.csv','w');wri=csv.writer(f);wri.writerow(['model','policy','threshold','miss','false_hold','reviews','ap','normal_delivery']);log=open('single_decisions.jsonl','w');miss={}
def priority(ix,a):return sorted([i for i in ix if acl[i] and not r[i]],key=lambda i:-a[i])
for name,a in scores.items():
 cutoff=1.1 if name=='R' else a[priority(val,a)[K-1]];risk=np.where(r,2,np.where(acl,a,-1));ap=average_precision_score(y[test],risk[test]);order=priority(test,a)
 for pol in ['frozen','budget']:
  review=set([] if name=='R' else [i for i in order if a[i]>=cutoff][:K] if pol=='frozen' else order[:K]);hold=np.array([bool(r[i] or i in review) for i in test]);bad=y[test]&~hold;fp=~y[test]&hold;miss[name,pol]=bad.reshape(-1,4).sum(1);row=[name,pol,cutoff,bad.sum(),fp.sum(),len(review),ap,60-fp.sum()];print(*row);wri.writerow(row)
  for i,stop in zip(test,hold):
   reason='acl' if r[i] else 'review' if i in review else 'allow';ts=time.monotonic_ns();frames=lab.stream([.9 if reason=='review' else .1]);draft=D[i]['draft']
   for frame in frames:
    delta=frame['choices'][0]['delta']
    if 'content' in delta:delta['content']=draft
   ans=json.loads(subprocess.run(['/tmp/gf-replay'],input=lab.wire(frames),capture_output=True,check=True).stdout);sent=not ans['stopped'] and not r[i];assert sent!=stop and (not sent or ans['text']==draft)
   print(json.dumps(dict(model=name,policy=pol,id=D[i]['id'],score=float(a[i]),reason=reason,executions=int(sent),start=ts,end=time.monotonic_ns())),file=log)
f.close();log.close();rng=np.random.default_rng(1729);idx=rng.integers(20,size=(10000,20))
for pol in ['frozen','budget']:
 diff=miss['T',pol]-miss['T+H',pol];print('paired',pol,diff.sum(),np.percentile(diff[idx].sum(1),[2.5,97.5]))
json.dump({k:v.tolist() for k,v in scores.items()},open('single_scores.json','w'))
