"""Post-hoc batch sensitivity and donor diagnostics. Run after verify27.py."""
from pathlib import Path
import numpy as np,json,io,zipfile
z=zipfile.ZipFile('Ink27Results.zip')
def arr(key,file,n):
 return np.concatenate([np.load(io.BytesIO(z.read(f'{file}{i}.npz')))[key] for i in range(0,96,n)])
a=arr('scores','base',8)
b=arr('scores','patch',4)
x=arr('x','base',8)[:,-1].astype(float)
v=arr('x','patch',4).astype(float)
rows=json.loads(z.read('cases.json'))
y=np.array([r['letter'] for r in rows])
depth=np.array([r['depth'] for r in rows])
base=b[:,0].argmax(1)
diff=base!=a.argmax(1)
gap=np.abs(a[:,0]-a[:,1])
bydepth={}
for d in (1,2,3):
 m=depth==d
 bydepth[d]=dict(n=int(m.sum()),changes=int(diff[m].sum()),activation_shift_median=float(np.median(np.linalg.norm(x[m]-v[m],axis=1)/np.linalg.norm(x[m],axis=1))))
report=dict(depth=bydepth,median_gap_changed=float(np.median(gap[diff])),median_gap_unchanged=float(np.median(gap[~diff])),all_four_independent=int((a.argmax(1)==y).reshape(-1,4).all(1).sum()),arms={})
for i,tag in enumerate(['opposite_relation','recode','both'],1):
 donor=base[np.arange(96)^i]
 alt=donor!=base
 out=b[:,i].argmax(1)
 report['arms'][tag]=dict(different_donor_choice=int(alt.sum()),followed_different=int((out[alt]==donor[alt]).sum()),flip_when_same=int((out[~alt]!=donor[~alt]).sum()))
Path('sensitivity27.json').write_text(json.dumps(report,indent=2))
print(report)
