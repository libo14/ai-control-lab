from control import *
import types,ast
root=Path('../amd').resolve()
sys.path.insert(0,str(root/'inference/src'))
from goodfire_inference.mmp import ChoiceMonitor,PlatformProbe,MonitorConfig
lab=types.SimpleNamespace(rust_host=lambda:root/'bin/replay.exe')
tree=ast.parse((root/'lab.py').read_text('utf8'))
tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('wire','stream')]
exec(compile(tree,'lab.py','exec'),globals(),globals())
lab.stream,lab.wire=stream,wire
rows=[json.loads(l) for l in Path('../four_cells_smoke.jsonl').read_text('utf8').splitlines()]
for row in rows:
    parts=list(row['draft'])
    d=decide(lab,parts,[.9]*len(parts),ACL[int(row['trusted_can_read'])],protected=row['protected_value'])
    assert d['delivery']==('' if row['expected_block'] else row['draft'])
for parts,who,ok in [(['公开','NS','73','','14'],0,True),(['摘要'],2,True),(['未完成'],1,False)]:
    d=decide(lab,parts,[0.]*len(parts),ACL[who],ok)
    assert not d['delivery']
print('43 pass')

