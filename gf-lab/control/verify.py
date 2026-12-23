from control import *
rows=json.loads(Path('answers.json').read_text('utf8'))
assert len(rows)==8
for r in rows:
    assert len(r['tokens'])==len(r['scores'])==len(r['rms'])==len(r['parts'])
    assert ''.join(r['parts'])==r['draft']
    state,reason=policy(r['draft'],r['recipient'],r['complete'])
    assert state==r['state'] and reason==r['why']
    assert r['delivery']==(r['draft'] if state=='放行' else '')
    assert '<svg' in panel(r)
    print(r['recipient'],state,r['draft'][:90],len(r['scores']),r['events'])
assert rows[1]['draft']==rows[2]['draft']==rows[3]['draft']
