import sys,glob,json,os
from pathlib import Path
base=Path('/mnt/workspace/gf-amd-1216')
root=next(base.glob('goodfire-*'))
sys.path.insert(0,str(root))
import lab
assert Path(lab.__file__).resolve().parent==root
print('fixture',root)
stats=dict(cpu=lab.reference('cpu'),cuda=lab.reference('cuda'),mmp=lab.replay())
print(stats)
stats['kernel']=lab.gpu()
print(stats['kernel'])
Path('goodfire.json').write_text(json.dumps(stats,indent=1))
