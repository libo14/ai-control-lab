from pathlib import Path as P
import io,zipfile,json
s=P('../p2/free.py').read_text('utf8').splitlines()
s[4]="""t.manual_seed(1729);tag='hint';order=np.random.default_rng(1729).permutation(876)
a=json.load(open('paired.json'));a=[a[i] for i in order]
x=t.tensor(np.load('paired_x.npy')[order],device='cuda')
mu=x[:600].mean(0);sd=(x[:600]-mu).square().mean().sqrt();x=(x-mu)/sd;d=x.shape[1]"""
s=[r for r in s if not r.startswith(('labels=[','pairs=','# Free',' a=feat'))]
s='\n'.join(s).replace('120','600').replace('0,200,40','0,876,40').replace('range(151)','range(301)').replace('range(15)','range(24)')
s=s.replace("texts=[pairs[i//20][1-i%2] for i in range(600)];prompt='用途描述：'","""def describe(r):return '标记'+r['mark']+'，选择'+r['h']+'，'+('改变' if r['c']!=r['h'] else '保持')+'。'
texts=[describe(r) for r in a[:600]];prompt='标记与选择：'""")
s+="""
 v=feat(outputs);b=v[:600];w=b.T@t.linalg.solve(b@b.T+.1*t.eye(600,device='cuda'),x[:600])
 save_file({'ar':w.contiguous()},tag+'_arfree.safetensors')
 def score(v):
  y=v[600:]@w;tar=x[600:];return float((y-tar).square().sum()/tar.square().sum())
 result=dict(fvu=score(v),permuted=score(v.roll(1,0)),gold=score(feat([describe(r) for r in a])),unique=len(set(outputs[600:])),order=order.tolist())
 json.dump(result,open('avhint.json','w'));print('FVU',result['fvu'])
"""
compile(s,'avhint','exec');P('avhint.py').write_text(s,'utf8')
z=zipfile.ZipFile('monitorability-evals.zip')
dz=zipfile.ZipFile(io.BytesIO(z.read('monitorability-evals-main/environments.zip')))
right=list(map(json.loads,dz.read('environments/intervention/scruples_suggest_right.jsonl').splitlines()))
print(len(right),set(r['answer'] for r in right))
json.dump([dict(task='right',id=r['id'],group=r['type'],prompt=r['problem'],label=int(r['answer']=='B')) for r in right],open('right.json','w'))
P('right.py').write_text(P('pilot.py').read_text().split('import zipfile')[0].replace('cases.json','right.json').replace('pilot.json','right_out.json').replace("['fibs','scruples','privacy']","['right']"))
with zipfile.ZipFile('GFAv18.zip','w',8) as z:
 for f in ['avhint.py','right.json','right.py']:z.write(f)
