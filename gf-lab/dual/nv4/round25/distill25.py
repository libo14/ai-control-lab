from data25 import *
import re,sys,hashlib
q=load('q4')
teacher=pred(q)
for g in range(6):
 i=tr[groups[tr]==g]
 teacher[i]=pred(q,tr[groups[tr]!=g])[i]
live='--qwen' in sys.argv
prefix='text_' if live else ''
if live:
 assert Path('draft.sha256').read_text().strip()==hashlib.sha256(json.dumps(draft).encode()).hexdigest()
 views=np.asarray(read('qwen.json'))
 assert views.shape==(360,2)
 teacher=views[:,0]
label=(teacher>=.5).astype(int)
text=[re.sub('[A-Z]{2}[0-9]{4}','#',s.split('。',1)[1]) for s in draft]
def grams(s):return [s[i:i+k] for k in (1,2) for i in range(len(s)-k+1)]
vocab=sorted(set(v for i in tr for v in grams(text[i])))
x=np.array([[float(v in s) for v in vocab] for s in text])
x/=np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))
# Two-character extractive cue selected by a text surrogate fitted to the out-of-fold teacher labels.
assoc=x[tr].T@(label[tr]-.5)
cue=[max([v for v in vocab if len(v)==2 and v in text[i]],key=lambda v:abs(assoc[vocab.index(v)]),default='??') for i in tr]
cv=sorted(set(cue));aux=np.eye(len(cv))[list(map(cv.index,cue))]
verified=tr[label[tr]==y[tr]]
scores={};results={};params={}
def fit(ids,target,seed,why=None,steps=150):
 rng=np.random.default_rng(seed)
 A=rng.normal(0,.14,(x.shape[1],32));B=rng.normal(0,.14,(32,1+len(cv)))
 for _ in range(steps):
  h=np.tanh(x[ids]@A);o=h@B
  err=np.zeros_like(o);err[:,0]=1/(1+np.exp(-o[:,0]))-target
  if why is not None:
   p=np.exp(o[:,1:]);err[:,1:]=.5*(p/p.sum(1,keepdims=True)-why)
  da=x[ids].T@((err@B.T)*(1-h*h))/len(ids)
  B-=.8*(h.T@err/len(ids)+.001*B)
  A-=.8*(da+.001*A)
 return 1/(1+np.exp(-(np.tanh(x@A)@B[:,0]))),A,B
for seed in [251,252,253]:
 rng=np.random.default_rng(seed)
 random=rng.choice(tr,len(verified),replace=False)
 subset=rng.choice(tr,40,replace=False)
 draws=rng.binomial(1,teacher[subset,None].clip(0,1),size=(40,3))
 if live:
  subset=rng.choice(tr,60,replace=False)
  draws=(views[subset]>=.5).astype(int)
 params[str(seed)+'_draws']=draws
 for k,ids,tgt,why in [('A',tr,y[tr],None),('B',tr,y[tr],None),('C',tr,label[tr],None),('D',tr,label[tr],aux),('Dshuffle',tr,label[tr],rng.permutation(aux)),('E',verified,label[verified],None),('Erandom',random,label[random],None),('F',subset,draws.mean(1),None)]:
  z,A,B=fit(ids,tgt,seed,why,0 if k=='A' else 150)
  name=k+str(seed)
  params[name+'A']=A;params[name+'B']=B;params[name+'ids']=ids
  scores.setdefault(k,[]).append(z)
scores={k:np.mean(a,0) for k,a in scores.items()}
scores['teacher']=teacher
for k,p in scores.items():
 results[k]={}
 for s,i in splits.items():
  wrong=i[label[i]!=y[i]]
  results[k][s]=dict(**metrics(p,i),teacher_errors=len(wrong),inherited=sum((p[wrong]>=.5)==label[wrong]))
winner=min('BCDEF',key=lambda k:results[k]['val']['brier'])
np.savez_compressed(prefix+'students.npz',vocab=vocab,cv=cv,cue=cue,**params)
np.savez(prefix+'predictions.npz',**scores)
save(prefix+'distill.json',dict(winner=winner,verified=len(verified),results=results))
print('val winner',winner,len(verified))
for k,d in results.items():print(k,*(f"{a['correct']}/{a['n']} {a['brier']:.3f}" for a in d.values()))
