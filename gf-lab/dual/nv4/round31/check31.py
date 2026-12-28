from pathlib import Path as P
import json,subprocess,zipfile,hashlib
doc=P('offline31.html').read_text(encoding='utf8')
js=doc.split('<script>')[1].split('</script>')[0]
tests="""const nodes={},document={getElementById(k){return nodes[k]??={value:k==='set'?'early_pair_supported':'',add(){},replaceChildren(){this.children=[]},appendChild(b){this.children.push(b)}}},createElement(){return {style:{}}}};class Option{constructor(t,v){this.value=v}}
"""+js+"""
for(const set of ['early_pair_supported','early_right_final_wrong','last_graph_right_model_wrong','all']){nodes.set.value=set;list();if(!nodes.prompt.textContent)throw Error('no prompt')}
for(let t=0;t<256;t++){nodes.row.value=t+1792;nodes.row.onchange();if(nodes.plot.children.length!==48)throw Error(t);nodes.plot.children[t%48].onclick();nodes.flip.onclick();if(idx!==(t^1))throw Error(t)}
console.log('256 cases, 48 positions, flip and filter checks passed')
"""
subprocess.run(['node','-'],input=tests,text=True,encoding='utf8',check=True)
files=[P(n) for n in ['offline31.py','offline31.json','cases31.jsonl','offline31.html','student.py','student.json','explore31.py','sensitivity31.py','sensitivity31.json','transitions31.json','design31.py','design31.json','check31.py']]+sorted(P('student').glob('*.npz'))
assert len(files)==61
with zipfile.ZipFile('Round31-offline.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f)
 z.writestr('sha256.json',json.dumps({f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=1))
with zipfile.ZipFile('Round31-offline.zip') as z:
 assert z.testzip() is None
 for f,h in json.loads(z.read('sha256.json')).items():assert hashlib.sha256(z.read(f)).hexdigest()==h
print('Offline archive verified',len(files))
