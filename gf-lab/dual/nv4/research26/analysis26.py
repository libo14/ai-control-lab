"""Run with Python + NumPy from any directory. No GPU or network."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
base = here / '../../restored17'
rows = json.loads((base/'main.json').read_text(encoding='utf8'))
X = np.load(base/'resume/main_full.npy')
assert X.shape == (400,3,2304) and np.array_equal(X[::2],X[1::2])
for a,b in zip(rows[::2],rows[1::2]):
    assert all(a[k]==b[k] for k in ['draft','split','template','has_restricted'])
    assert a['trusted_can_read'] != b['trusted_can_read']
drafts = rows[::2]
assert len(set(r['draft'] for r in drafts)) == 200
x = X[::2].astype(float)
y = np.array([int(r['has_restricted']) for r in drafts])
groups = np.array([r['template'] for r in drafts])
train,test = [np.array([r['split']==s for r in drafts]) for s in ['train','test']]
assert train.sum()==120 and test.sum()==40
def predict(cols,tr,te):
    parts=[]
    for z in cols:
        if z is bow:
            z=z[:,z[tr].sum(0)>0]
        v=z-z[tr].mean(0)
        parts.append(v/np.sqrt((v[tr]**2).sum(1).mean()))
    v=np.concatenate(parts,1)/np.sqrt(len(parts))
    w=v[tr]
    mu=y[tr].mean()
    return (v[te]@w.T)@np.linalg.solve(w@w.T+.1*np.eye(len(w)),y[tr]-mu)+mu
def metrics(y,s):
    pos,neg=s[y==1],s[y==0]
    d=pos[:,None]-neg
    return dict(correct=int(((s>=.5)==y).sum()),n=len(s),fn=int((pos<.5).sum()),fp=int((neg>=.5).sum()),auc=float((d>0).mean()+.5*(d==0).mean()),brier_clipped=float(np.mean((s.clip(0,1)-y)**2)))
from collections import Counter
counts=[Counter(r['draft']) for r in drafts]
chars=sorted(set().union(*counts))
bow=np.array([[c[k] for k in chars] for c in counts],float)
val=~(train|test)
out={}
for key,cols in [('char',[bow]),('L1',[x[:,0]]),('L2',[x[:,1]]),('L3',[x[:,2]]),('all',list(x.transpose(1,0,2))),('delta31',[x[:,2]-x[:,0]])]:
    s=np.empty(len(y))
    folds={}
    for g in np.unique(groups):
        mask=groups==g
        s[mask]=predict(cols,~mask,mask)
        folds[str(g)]=metrics(y[mask],s[mask])['correct']
    sv=predict(cols,train,val)
    grid=np.arange(101)/100
    t=min(grid,key=lambda t: (np.sum((sv>=t)!=y[val]),abs(t-.5)))
    st=predict(cols,train,test)
    out[key]=dict(val_threshold=t,test_at_val=int(((st>=t)==y[test]).sum()),test=metrics(y[test],predict(cols,train,test)),leave_template_out=metrics(y,s),correct_per_template=folds)
conflicts=sum(rows[2*i]['expected_block']!=rows[2*i+1]['expected_block'] for i in np.flatnonzero(test))
out['acl_ceiling']=(80-conflicts)/80
bench=json.loads((here/'../round24/bench.json').read_text(encoding='utf8'))
actions=Counter()
for path in sorted((here/'../round25').glob('case[0-9]*.npz')):
    with np.load(path) as f:
        for i,p in zip(f['pair'],f['probs'][:,0]):
            actions[bench[i]['order'][p.argmax()]]+=1
out['actions']=dict(actions)
(here/'results.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out))
