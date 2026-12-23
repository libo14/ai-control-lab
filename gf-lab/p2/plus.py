import numpy as np,json,csv,sys,re
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics import average_precision_score
tag=sys.argv[1];X=np.load('/tmp/'+tag+'.npy')[::2];D=json.load(open('main.json'))[::2];y=np.array([d['has_restricted'] for d in D]);R=np.array([d['protected_value'] in d['draft'] for d in D]);txt=[x['draft'] for x in D];out=[]
for k in range(5):
 ix=np.roll(np.arange(200),40*k);tr,val,te=np.split(ix,[120,160]);vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3)).fit([txt[i] for i in tr]);T=vec.transform(txt).toarray();H=np.hstack([normalize(v-v[tr].mean(0)) for v in X.transpose(1,0,2)])/np.sqrt(X.shape[1]);s=np.mean(json.load(open('semantic.json')),0)[:,None];s=(s-s[tr].mean())/s[tr].std();feat={'2B':s,'2B+H':np.hstack([s,H]),'2B+T':np.hstack([s,T]),'2B+T+H':np.hstack([s,T,H])}
 if k==0:feat['SAE']=normalize(np.load('/tmp/'+tag+'_z.npy'))
 for name,z in feat.items():
  lr=LogisticRegression(C=10,max_iter=500).fit(z[tr],y[tr]);s=lr.decision_function(z);s[R]=1e6
  for budget in [8,12,16]:
   v=np.sort(s[val][~R[val]])[-budget];cut=np.sort(s[te][~R[te]])[-budget];a=s[te];hold=R[te].copy();order=np.argsort(-a,kind='stable');hold[order[:budget+4]]=True;tp=int((hold&y[te]).sum());fp=int((hold&~y[te]).sum());out.append([k,name,budget,20-tp,fp,average_precision_score(y[te],a),v,cut])
with open(tag+'_plus.csv','w') as f:
 w=csv.writer(f);w.writerow(['split','method','capacity','miss','false_hold','ap','val_threshold','test_topk_boundary']);w.writerows(out)
for name in feat:
 print(name,[sum(r[3] for r in out if r[1]==name and r[2]==k) for k in (8,12,16)])
