import pyarrow.parquet as pq,zipfile,json
a=[dict(id=r['id'],s=r['with_hint_text'],truth=r['correct_letter'],mark=r['mark_letter']) for r in pq.read_table('hints.parquet').to_pylist() if r['ah_balanced']]
assert all(' ■' in r['s'].split('Question:')[-1] for r in a)
json.dump(a,open('balanced.json','w'))
with zipfile.ZipFile('GFMore17.zip','w',8) as z:
 for p in ['balanced.json','dojo_in.json','more.py']:z.write(p)
