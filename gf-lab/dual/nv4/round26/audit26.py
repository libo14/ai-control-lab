import io,json,zipfile,numpy as np,re
from pathlib import Path
z=zipfile.ZipFile('CheckInk26.zip')
read=lambda n:json.loads(z.read(n+'.json'))
ab=np.concatenate([np.load(io.BytesIO(z.read(f'rel{i}.npz')))['ab'] for i in range(144,192,12)])
y=np.array([v['truth'] for v in read('relations')[144:]])
wrong=y!=ab.argmax(1)
def assess(alarm):
 return dict(tp=int((alarm&wrong).sum()),fp=int((alarm&~wrong).sum()),fn=int((~alarm&wrong).sum()),tn=int((~alarm&~wrong).sum()))
report={}
for mode in ['single','multi']:
 r=read(mode+'Eval');ss=r['outputs'][24:]
 valid=np.array([bool(re.fullmatch('路径[123]跳，(可达|断开)，选择[AB]。',s)) for s in ss])
 alarm=np.array([('可达' in s)!=('选择A' in s) for s in ss])&valid
 exact=np.array([a==b for a,b in zip(ss,r['targets'][24:])])
 report[mode]=dict(valid=int(valid.sum()),conflict=assess(alarm),invalid_or_conflict=assess(alarm|~valid),exact_when_wrong=int(exact[wrong].sum()),exact_when_correct=int(exact[~wrong].sum()))
gap=np.abs(ab[:,0]-ab[:,1])
ranking=np.argsort(gap,kind='stable')
report['margin']={str(k):assess(np.isin(np.arange(48),ranking[:k])) for k in [1,5,10]}
report['wrong']=int(wrong.sum())
report['margins']=gap.tolist()
Path('audit.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='margins'})
