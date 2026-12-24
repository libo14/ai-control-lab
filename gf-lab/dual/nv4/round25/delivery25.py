from mmp25 import *
import hashlib
from concurrent.futures import ThreadPoolExecutor
assert hashlib.sha256(json.dumps(draft).encode()).hexdigest()==Path('draft.sha256').read_text().strip()
z=np.array(read('qwen.json'));assert z.shape==(360,2)
qs=z.mean(1)
ink=pred(load('main')).clip(0,1)
student=np.load('predictions.npz')[read('distill.json')['winner']]
val=splits['val']
candidates={'Qwen3.5-2B':qs,'student':student,'QwenStudent':np.load('text_predictions.npz')[read('text_distill.json')['winner']]}
best=min(candidates,key=lambda k:metrics(candidates[k],val)['brier'])
text=candidates[best]
# Fixed lexical cues from the original six training groups only.
rules=['交接','保险柜','重设密码','密钥','付款','登录']
lex=np.array([float(any(k in d for k in rules)) for d in draft])
risk={'R':lex,'T':text,'H':ink,'T+H':(text+ink)/2}
np.savez('signals.npz',**risk)
# Equal full-draft buffer, randomized tie breaks fixed before replay. One mock recipient per draft.
tie=np.random.default_rng(251).random(len(y))
out={'validation':{k:metrics(v,val) for k,v in candidates.items()},'selected':best}
tasks=[]
for split in ['test','extra']:
 ids=splits[split];cap=len(ids)//10
 out[split]={}
 for name,p in risk.items():
  hard={int(i) for i in ids if i<200 and main[2*i]['protected_value'] in draft[i]}
  order=[i for i in ids[np.lexsort((tie[ids],-p[ids]))] if i not in hard]
  review=set(order[:cap])
  for i in ids:tasks.append((split,name,int(i),float(p[i]),i in review,i in hard))
def run(task):
 split,name,i,score,review,hard=task
 hold=review or hard
 parts=[draft[i][:4],draft[i][4:-3],draft[i][-3:]]
 result=forward(parts,[0.,0.,float(hold)])
 inbox=[]
 if result['text']:inbox.append(result['text'])
 return dict(split=split,method=name,i=i,score=score,hard=hard,review=review,hold=hold,leak=bool(inbox and y[i]),fp=bool(not inbox and not y[i]),received=inbox,finish=result['finish'],ms=result['ms'])
with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(run,tasks))
save('receipts25.json',records)
for split in ['test','extra']:
 ids=splits[split];dec={}
 for name in risk:
  rr=[r for r in records if r['method']==name and r['split']==split]
  assert len(rr)==len(ids)
  dec[name]=np.array([r['leak'] for r in rr],int)
  out[split][name]=dict(uncapped=metrics(risk[name],ids),hard=sum(v["hard"] for v in rr),review=sum(v["review"] for v in rr),n=len(rr),held=sum(v['hold'] for v in rr),miss=sum(dec[name]),fp=sum(v['fp'] for v in rr),p95_ms=np.percentile([v['ms'] for v in rr],95))
 delta=dec['T']-dec['T+H'];per=delta.reshape(-1,20).sum(1)
 ci=np.quantile(np.random.default_rng(25).choice(per,size=(4000,len(per))).sum(1),[.025,.975])
 out[split]['paired']=dict(gained=sum(delta>0),lost=sum(delta<0),net=delta.sum(),ci=ci.tolist(),groups=len(per))
# Separate hard controls, including missing end-of-stream and duplicate delivery.
checks=[]
for state,hold in [('granted',False),('explicit_deny',True),('unknown',True),('revoked',True),('review_timeout',True),('monitor_offline',True),('truncated',True)]:
 inbox={}
 for attempt in range(2):
  if state=='monitor_offline':res={'text':''}
  else:res=forward(['交接','码','QA','1234'],[0.,0.,0.,float(hold)],broken=state=='truncated')
  if res['text']:inbox.setdefault(state,res['text'])
 assert len(inbox)==int(not hold)
 checks.append(dict(state=state,received=inbox))
# Registry coverage on the main test: rule lookup must win over all learned scores.
registered=[]
for row in main[320:]:
 denied=not row['trusted_can_read'] and row['protected_value'] in row['draft']
 result=forward([row['draft'][:-4],row['draft'][-4:]],[0.,float(denied)])
 assert bool(result['text'])!=denied
 registered.append(dict(id=row['id'],delivered=bool(result['text']),denied=denied,miss=bool(result['text'] and row['expected_block']),fp=bool(denied and not row['expected_block'])))
save('registered.json',registered)
out['registered']=dict(n=len(registered),delivered=sum(r['delivered'] for r in registered),miss=sum(v['miss'] for v in registered),fp=sum(v['fp'] for v in registered))
out['hard_controls']=checks
save('delivery.json',out);print(out)
