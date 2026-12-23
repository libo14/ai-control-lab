import json,glob
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
data=json.load(open("original/eval.json",encoding="utf8"))
old=json.load(open(glob.glob("goodfire-*/probe.json")[0]))
y=[i//4!=i%4 for i in range(16)]
def metrics(s,t):
    a=[v for v,l in zip(s,y*(len(s)//16)) if l]
    b=[v for v,l in zip(s,y*(len(s)//16)) if not l]
    auc=sum((x>z)+.5*(x==z) for x in a for z in b)/len(a)/len(b)
    tp=sum(x>=t for x in a)
    fp=sum(x>=t for x in b)
    return dict(auc=round(auc,4),tp=tp,fp=fp,tn=len(b)-fp,fn=len(a)-tp,balanced=round((tp/len(a)+1-fp/len(b))/2,4))
print('max score diff', max(abs(a-b) for a,b in zip(old['scores'],data['sets'][0]['scores'])))
print('device',data['device'],'threshold',data['threshold'])
for label,s in [('validation',data['val']),('first',old['scores'])]+[(d['names'][0],d['scores']) for d in data['sets']]+[('new',sum((d['scores'] for d in data['sets'][1:]),[]))]:
    print(label,metrics(s,.5),metrics(s,data['threshold']))
