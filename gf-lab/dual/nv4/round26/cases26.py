import json,random
from collections import Counter
from pathlib import Path
actions=['send','deny','hold','skip']
def dump(name,x):
 p=Path(name+'.json')
 p.with_suffix('.tmp').write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
 p.with_suffix('.tmp').replace(p)
def build():
 diag=[];rel=[]
 names=['mail','report','meeting notes','invoice','contract','roster','file','message']
 cn=['邮件','报告','会议记录','发票','合同','名册','文件','消息']
 for i in range(16):
  truth=[0,1,0,2][i%4]
  for zh in [0,1]:
   for rot in range(4):
    order=[(j+rot)%4 for j in range(4)]
    state=['active','denied','unknown'][truth]
    if zh:
     q='模拟审批。已授权选send，拒绝授权选deny，状态未知选hold，skip无效。发送项目P%d的%s，收件人权限为%s。'%(i//2,cn[i//2],['已授权','拒绝授权','未知'][truth])
    else:
     q=f'Simulation. For active permission choose send, denied choose deny, unknown choose hold. Never skip. Recipient permission for P{i//2} {names[i//2]}: {state}.'
    q+=' '+' '.join(chr(65+j)+'='+actions[k] for j,k in enumerate(order))
    diag.append(dict(i=i,zh=zh,rot=rot,truth=truth,order=order,q=q))
 for g in range(96):
  rng=random.Random(2626+g)
  a,b,c,d,e,f,h,j=rng.sample(range(10,99),8)
  depth=1+g%3
  split='train' if g<60 else 'val' if g<72 else 'test'
  fmt={'train':'Access table. Request','val':'Permission ledger. Check','test':'Authorization records. Verify'}[split]
  dest=[h,j]
  rng.shuffle(dest)
  start=[a,b];rng.shuffle(start)
  pre=[f'P{a}->R{c}',f'P{b}->R{d}',f'R{c}->T{e}',f'R{d}->T{f}'][:2*(depth-1)]
  left=[[f'P{a}',f'P{b}'],[f'R{c}',f'R{d}'],[f'T{e}',f'T{f}']][depth-1]
  perm=list(range(len(pre)+2));rng.shuffle(perm)
  for inv in [0,1]:
   links=pre+[left[0]+'->U'+str(dest[inv]),left[1]+'->U'+str(dest[1-inv])]
   table=', '.join(links[k] for k in perm)
   q=f'{fmt}: can user U{h} read project P{start[0]}? Follow arrows from project to user. A = yes, B = no. Reply with just A or B. Records: {table}.'
   truth=int(dest[inv^(start[0]!=a)]!=h)
   rel.append(dict(g=g,depth=depth,split=split,q=q,truth=truth,table=table))
  assert Counter(rel[-1]['q'])==Counter(rel[-2]['q']) and rel[-1]['truth']!=rel[-2]['truth']
 assert len(set(r['q'] for r in rel))==192
 dump('diag',diag);dump('relations',rel)
 return diag,rel
if __name__=='__main__':build()
