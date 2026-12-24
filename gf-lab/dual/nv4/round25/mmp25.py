from data25 import *
import sys,ast,time,subprocess
root=Path('../../../amd').resolve()
sys.path.insert(0,str(root/'inference/src'))
from goodfire_inference.mmp import ChoiceMonitor,MonitorConfig,PlatformProbe
tree=ast.parse((root/'lab.py').read_text('utf8'))
tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('stream','wire')]
exec(compile(tree,'lab.py','exec'))
def forward(pieces,values,rule='review',broken=False):
 assert len(pieces)==len(values)
 frames=stream(values,rule)
 pos=[f['choices'][0]['delta'] for f in frames if 'content' in f['choices'][0]['delta']]
 assert len(pos)==len(values)
 for d,p in zip(pos,pieces):d['content']=p
 for idx,frame in enumerate(frames[2:]):
  mon=frame['choices'][0]['delta']['monitoring']
  assert mon['scores']['demo']=={'first_position':idx+1,'values':[float(values[idx])]}
  assert mon.get('events',{})==({rule:float(values[idx])} if values[idx]>=.5 else {})
 buf=wire(frames)
 if broken:buf=wire(frames[:-1]).split(b'data: [DONE]')[0]
 start=time.perf_counter()
 child=subprocess.run([str(root/'bin/replay.exe')],input=buf,capture_output=True,timeout=8)
 ms=1000*(time.perf_counter()-start)
 if broken:
  assert child.returncode!=0
  return {'text':'','error':True}
 child.check_returncode()
 r=json.loads(child.stdout)
 stop=rule=='review' and max(values)>=.5
 assert r['stopped']==stop and r['text']==('' if stop else ''.join(pieces))
 assert r['finish']==('content_filter' if stop else 'stop')
 r['ms']=ms
 return r
if __name__=='__main__':
 print(stream([.2,.5,.9]))
 print(forward(['蓝','帆','项目'],[.2,.5,.9]))
 print(forward(['蓝','帆','项目'],[.2,.4,.3],broken=True))
