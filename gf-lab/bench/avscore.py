import numpy as np,json,re,collections,pathlib
P=pathlib.Path
read=lambda p:json.loads(P(p+'.json').read_text('utf8'))
d=read('avhint');a=read('paired');t=read('hint_texts')
assert len(t)==len(a)==len(d['order'])==876
a=[a[i] for i in d.pop('order')]
def fields(r):return (r['mark'],r['h'],'改变' if r['c']!=r['h'] else '保持')
def parse(s):
 m=re.fullmatch('标记([A-D])，选择([A-D])，(改变|保持)。',s)
 return m.groups() if m else ('','','')
def ev(pred):
 y=list(map(fields,a[600:]));return [sum(p[i]==r[i] for p,r in zip(pred,y)) for i in range(3)]+[sum(p==r for p,r in zip(pred,y))]
d['correct']=ev(list(map(parse,t[600:])));d['parsed']=sum(bool(parse(s)[0]) for s in t[600:])
d['majority']=ev([tuple(collections.Counter(fields(r)[j] for r in a[:600]).most_common(1)[0][0] for j in range(3))]*276)
d['swapped']=ev(list(map(parse,t[601:]+t[600:601])))
print(d);P('avscore.json').write_text(json.dumps(d,indent=2))
