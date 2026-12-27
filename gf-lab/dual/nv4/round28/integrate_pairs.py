from pathlib import Path
p=Path('make28.py')
s=p.read_text(encoding='utf8')
i=s.index("doc+='</section><section id=\"budget")
s=s[:i]+"""if P('paired26.json').exists():
 d=load('paired26')
 doc+='<h3>模型是否随权限和编码改变选择？</h3><p>每次只改变最后一跳的去向，或只对调 A/B 的定义，正确答案都应随之翻转。两种对照各有 48 对。翻转表示模型有响应，两个方向也可能都答错。候选同分时按 A 计。</p>'
 doc+=table('模型|选 A / B|同分|关系改变后翻转 / 48|编码改变后翻转 / 48',[(labels[k],join(v['letters']),v['ties'],v['relation'],v['reverse']) for k,v in d.items() if k in models])
 if 'paired' in d:
  r=d['paired'];n,q,i,b=r['counts']
  doc+=f'<p>同一批题中，两者都错 {n} 题，仅 Qwen4 答对 {q} 题，仅 Inkling 答对 {i} 题，两者都对 {b} 题。Inkling 比 Qwen4 多答对 {r["ink_minus_q4"]} 题，按图配对重采样 10,000 次的 95% 差值区间为 {r["ci"]} 题。</p>'
"""+s[i:]
i=s.index("doc+='<p>DSH 仅")
s=s[:i]+"""if P('paired26.json').exists():
 doc+='<h3>离线回放中哪些错误没有被拦下？</h3><p>还原每题的 A/B 定义，区分本应拒绝却允许和本应允许却拒绝两种错误。每类各有 48 题。后两列只统计联合监控分配为 pass 的错误。回放不执行真实授权，也未模拟复核人员如何处置。</p>'
 doc+=table('模型|错误允许 / 48|错误拒绝 / 48|漏过的错误允许|漏过的错误拒绝',[(labels[k],*[v[key] for key in ['false_allow','false_deny','passed_false_allow','passed_false_deny']]) for k,v in load('paired26').items() if k in models])
"""+s[i:]
p.write_text(s.replace("'compare26.py',","'paired26.py','paired26.json','compare26.py',").replace('和 <code>python compare26.py</code>','、<code>python compare26.py</code> 和 <code>python paired26.py</code>'),encoding='utf8')
