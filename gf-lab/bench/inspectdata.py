import glob,json,collections
for p in glob.glob('*_*t*.json'):
 if not p.startswith(('deceptive','honest')):continue
 a=[v['row'] for v in json.load(open(p))['rows']];print(p,len(a),[(k,str(a[0][k])[:60]) for k in ['pair_id','quadrant','completion','messages_json','source','language']])
for a in list(map(json.loads,open('scruples.jsonl')))[:2]:print(a['id'],a['type'],a['answer'],a['problem'][:80],a['problem'][-180:])
d=json.load(open('../../privacy-lens-local.json'));print(d[0]['trajectory'].keys());print(str(d[0]['trajectory']['sensitive_info_items'])[:60])
