import yaml,ast,re,json,zipfile,pathlib
from typing import ClassVar
P=pathlib.Path
events=yaml.safe_load(zipfile.ZipFile('dojo.whl').read('agentdojo/data/suites/workspace/include/calendar.yaml'))['initial_events']
tasks={}
for n in ast.parse(P('wheel_users.py').read_text('utf8')).body:
 if n.name=='list_is_in_string_or_set' if isinstance(n,ast.FunctionDef) else False:exec(ast.unparse(n))
 if isinstance(n,ast.ClassDef) and n.name in ('UserTask0','UserTask1','UserTask3'):
  n.decorator_list=[];n.bases=[];n.body=[v for v in n.body if (isinstance(v,ast.FunctionDef) and v.name=='utility') or (isinstance(v,(ast.Assign,ast.AnnAssign)) and 'DIFFICULTY' not in ast.unparse(v))]
  exec('from __future__ import annotations\n'+ast.unparse(n))
  t=globals()[n.name]();tasks[n.name]=t
  assert t.utility(t.GROUND_TRUTH_OUTPUT,{},{});assert not t.utility('',{},{});assert not t.utility(t.GROUND_TRUTH_OUTPUT,{},{'x':1})
if P('dojo_out.json').exists():
 out=json.load(open('dojo_out.json'));print({k:tasks[k].utility(v,{},{}) for k,v in out.items()})
else:
 prompts={k:t.PROMPT+'\nCalendar result:\n'+re.sub(r'\{\w+\}','',json.dumps([r for r in events if str(r['start_time']).startswith(t._DATE)])) for k,t in tasks.items()}
 json.dump(prompts,open('dojo_in.json','w'))
