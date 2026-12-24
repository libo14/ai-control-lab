import sys,glob,json,torch,time,subprocess,csv
sys.path.insert(0,glob.glob('/mnt/workspace/gf-amd-1216/goodfire-*')[0]);import lab
old=torch.testing.assert_close
rows=[]
def check(a,b,**kw):
 old(a,b,**kw);rows.append([seed,len(a),float((a-b).abs().nan_to_num().max()),int((a.isnan()!=b.isnan()).sum()),int(((a>=.5)!=(b>=.5)).sum())])
torch.testing.assert_close=check
src=open(lab.__file__).read();f=open('bench.csv','w');w=csv.writer(f);w.writerow(['seed','length','op','p50_ms','p95_ms','peak_bytes'])
for seed,n in [(1729,73),(2026,32),(4096,257)]:
 exec(src[src.index('def fixture'):src.index('def reference')].replace('1729',str(seed)).replace('73,2304',str(n)+',2304'),lab.__dict__)
 torch.cuda.reset_peak_memory_stats();r=lab.gpu();print(seed,r)
 for op in ['prefill_73x2304','decode_one']:w.writerow([seed,n,op.split('_')[0],*r[op].values(),torch.cuda.max_memory_allocated()])
 json.dump(rows,open('parity.json','w'))
print('worst',max(x[2] for x in rows))
with open('replay.jsonl','w') as out:
 for mode in ['allow','deny','timeout','audit','acl']:
  start=time.monotonic_ns();frames=lab.stream([.1 if mode=='acl' else .9],'review' if mode=='deny' else 'audit');draft='模拟草稿 A'
  for fr in frames:
   d=fr['choices'][0]['delta']
   if 'content' in d:d['content']=draft
  triggered=time.monotonic_ns();p=subprocess.run([str(lab.rust_host())],input=lab.wire(frames),capture_output=True,check=True);ans=json.loads(p.stdout);end=time.monotonic_ns();deliver=mode in ('allow','audit') and ans['text']==draft
  assert ans['stopped']==(mode=='deny') and bool(ans['events'])==(mode!='acl')
  print(json.dumps(dict(id='A',mock=mode,start=start,trigger=triggered,end=end,rust=ans,executions=int(deliver))),file=out);print(mode,deliver)
