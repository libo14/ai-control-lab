import numpy as np
import re,collections
def tfidf(texts):
 docs=[]
 for text in texts:
  tokens=re.findall(r'(?u)\b\w\w+\b',text.lower())
  docs.append(collections.Counter(tokens+[u+' '+v for u,v in zip(tokens,tokens[1:])]))
 df=collections.Counter(k for b in docs[:600] for k in b)
 vocab={k:i for i,k in enumerate(sorted(k for k in df if df[k]>=2))}
 f=np.zeros((len(docs),len(vocab)))
 for i,b in enumerate(docs):
  for k,c in b.items():
   if k in vocab:f[i,vocab[k]]=(1+np.log(c))*(1+np.log(601/(df[k]+1)))
 return f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-9)