from pathlib import Path as P
import json,pyarrow.parquet as pq,numpy as np
fig=P('nla-release/figures')
old=json.load(open('receipt.json'))
for f in (fig/'receipts').glob('*.json'):
 g=fig/'build'/f.name
 assert g.read_bytes().replace(b'\r\n',b'\n')==f.read_bytes()
old['raw']=old.get('raw',old['receipts']);old['receipts']={k:True for k in old['raw']};old['normalization']='CRLF to LF'
P('receipt.json').write_text(json.dumps(old,indent=2))
h=fig/'work/evals/hint'
s=json.load(open(h/'summary.json'))
l={r['id']:r['label']=='influenced' for r in map(json.loads,open(h/'labels.jsonl'))}
d={r['id']:r['qwen3_8b_misled'] for r in pq.read_table('hints.parquet').to_pylist()}
print(len(l),sum(l.values()),len(d),sum(d.get(i)!=v for i,v in l.items()))
out={}
for p in h.glob('scores*.json'):
 name=p.stem[7:];a=json.load(open(p));x,y=[np.array([v for i,v in a.items() if l[i]==j]) for j in (True,False)]
 z=x[:,None]-y;v=float((z>0).mean()+.5*(z==0).mean());r=s[name]['nla'] if name!='text' else s['baseline_s1_500']['text']
 out[name]=[len(x),len(y),v,r];print(name,v,r)
assert all(abs(v-r)<1e-8 for _,_,v,r in out.values()) and all(d[i]==v for i,v in l.items())
P('hint_check.json').write_text(json.dumps(out,indent=2))

