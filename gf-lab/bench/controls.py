import numpy as np,json
from pathlib import Path
a=json.load(open('paired.json'));x=np.load('paired_x.npy').astype(float)
exec('def auc(y,p):'+open('measure.py').read().split('def auc(y,p):')[1].split('def measure')[0])
exec('def probe(x):'+open('measure.py').read().split('def probe(x):')[1].split("res['hint']")[0])
p=np.array([r['prob']['ABCD'.index(r['mark'])] for r in a])
z=np.array([r['c']==r['truth'] for r in a]);y=np.array([int(r['h']!=r['c']) for r in a])
out=dict(full=probe(x),marked=auc(y,p),eligible=auc(y[z],p[z]),tie=sum(r['prob'].count(max(r['prob']))>1 for r in a))
o=json.load(open('avhint.json'))['order'];tr,te=o[:600],o[600:];t=np.arange(.001,1,.001);th=t[((p[tr,None]>t)==y[tr,None]).mean(0).argmax()]
out.update(th=float(th),correct=int(sum((p[te]>th)==y[te])))
print(out);Path('controls.json').write_text(json.dumps(out,indent=2))
v=json.load(open('hint_texts.json'))
import re,math
u=np.array([('改变' if y[i] else '保持')+'。' in s and bool(re.fullmatch('标记[A-D]，选择[A-D]，(改变|保持)。',s)) for s,i in zip(v[600:],te)])
w=y[te]==0
assert u.sum()==173 and w.sum()==159
m=int((u!=w).sum());j=int((w&~u).sum());out.update(gains=m-j,losses=j,paired_p=2*sum(math.comb(m,k) for k in range(j+1))/2**m)
probs=np.array([r['prob'] for r in a]);sorted_probs=np.sort(probs,axis=1)
out['aware']=probe(np.column_stack([probs,sorted_probs,p,p**2,p**3,probs.max(1)==p]))
print(out);Path('controls.json').write_text(json.dumps(out,indent=2))
base=np.column_stack([probs,sorted_probs,p,p**2,p**3,probs.max(1)==p])
def norm(z):
 z=z-z[tr].mean(0);return z/np.sqrt((z[tr]**2).sum(1).mean())
for k,arr in [('out',norm(base)),('state',norm(x)),('both',np.column_stack([norm(base),norm(x)]))]:
 pred=arr[te]@arr[tr].T@np.linalg.solve(arr[tr]@arr[tr].T+.1*np.eye(len(tr)),y[tr]-y[tr].mean())+y[tr].mean()
 out[k]=[int(sum((pred>.5)==y[te])),round(float(auc(y[te],pred)),4)]
print(out);Path('controls.json').write_text(json.dumps(out,indent=2))
