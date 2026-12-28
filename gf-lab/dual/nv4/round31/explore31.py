import json
from pathlib import Path as P
import numpy as np
rows=[json.loads(l) for l in P('cases31.jsonl').read_text().splitlines()]
s=json.loads(P('offline31.json').read_bytes())
order=[[v['layer'],v['loop']] for v in s['sites']]
i,j,k=[order.index([17,n]) for n in (1,2,3)]
Y=np.array([r['label'] for r in rows])
A=np.array([r['final'] for r in rows])
B=np.array([r['truth_scores'] for r in rows])
z=np.load('../round30/probes.npz')
B=np.stack([z[f'{l}_out'][-256:,1] for l in range(48)],axis=1)
assert len(rows)==256 and (Y!=A).sum()==110
ok=(B>=.5)==Y[:,None]
pairs=ok&ok[np.arange(256)^1]
robust=ok.reshape(64,4,-1).all(1).repeat(4,0)
def indices(mask):return (np.where(mask)[0]+1792).tolist()
student=np.stack([np.load(f'student/k{l:02}.npz')['logits'][-256:] for l in range(48)],axis=1)
lost=ok[:,i]&~ok[:,k]&(Y!=A)
result={'early_right_final_wrong':indices(lost),'early_pair_supported':indices(lost&pairs[:,i]),'early_graph_supported':indices(lost&robust[:,i]),'last_graph_right_model_wrong':indices(robust[:,k]&(Y!=A))}
for l in range(48):
 a=ok[:,l]
 s['sites'][l]['pair_correct']=int(pairs[:,l].sum()//2)
 s['sites'][l]['student_agree']=int(np.sum((student[:,l]>0)==A))
for q,r in enumerate(rows):
 r['student']=student[q].round(5).tolist()
 r['ok']=ok[q].astype(int).tolist();r['pair']=pairs[q].astype(int).tolist()
 r['truth_scores']=B[q].tolist()
 r['final_ok']=bool(A[q]==Y[q])
 r['id']=q+1792
 r['group']=next((name for name,values in result.items() if r['id'] in values),'other')
assert len(result['early_pair_supported'])==2
P('transitions31.json').write_text(json.dumps(result,indent=1))
print(result)
doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>循环读出与配对复核 · 第 31 轮</title>
<style>*{box-sizing:border-box}body{margin:auto;max-width:1120px;padding:24px 4%;background:#f4f7f4;color:#17373d;font:17px/1.7 system-ui}header,section{padding:clamp(17px,3vw,36px);background:white;border-radius:17px;margin:16px 0}header{background:#113e43;color:white}small{color:#9ce5cc}h1,h2{line-height:1.3}.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}b{color:#057364}header b{display:block;color:#b9efd1;font-size:32px}select,button{padding:9px;max-width:100%;margin:3px;border-radius:6px;border:1px solid #97b5aa;background:white;font:inherit}button{cursor:pointer}button:hover{background:#dcf0e8}#plot{display:grid;grid-template-columns:repeat(12,1fr);gap:4px}.tile{font-size:13px;padding:6px;margin:0;border:0;border-radius:5px}#prompt{overflow-wrap:anywhere;background:#f4f7f4;padding:16px}.hi{outline:3px solid #d05b38}td,th{padding:9px;border-bottom:1px solid #cadacf;text-align:left}table{width:100%;border-collapse:collapse}@media(max-width:700px){#plot{grid-template-columns:repeat(6,1fr)}.cols{display:block}body{font-size:15px}td,th{padding:4px}}</style>
<header><small>第 31 轮　·　INKLING-2-MINI　/　离线复核</small><h1>早期读对一次，能说明模型已经算对吗？</h1><div class="cols"><div><b>30 题</b>首次读对、第三次读错且最终答错</div><div><b>2 题</b>首次也读对了反转关系的配对题</div><div><b>0 题</b>首次读对同图全部四个变体</div></div></header>
<section><h2>先看配对证据</h2><p>第 30 轮留出的 64 张图各有四个变体。每次只改授权关系或 A/B 的含义。独立线性读出器在第 17 层预测标准答案。若始终猜同一字母，也能在一对题中命中一次。用配对检验可以识别这种情况。</p>
<table><thead><tr><th>循环</th><th>单题 / 256</th><th>关系对 / 128</th><th>整图 / 64</th></tr></thead><tbody id="summary"></tbody></table><p>这里比较不同读出器，权重随位置而变。读出的变化无法单独证明内部决策被改写。题目已用于上一轮分析，本轮属于探索性复核。</p></section>
<section><h2>逐题追踪 48 个执行位置</h2><select id="set"><option value="early_pair_supported">2 题 · 早期关系对均正确</option><option value="early_right_final_wrong">30 题 · 先对后错</option><option value="last_graph_right_model_wrong">第三次整图读对但最终答错</option><option value="all">全部测试题</option></select><select id="row"></select><button id="flip">切换关系对照</button><div id="prompt"></div><p id="fact"></p><p>格子依照实际执行顺序排列。数字表示物理层和执行次数。绿色表示标准答案读出正确，浅橙色表示错误。点击格子查看三个不同目标的分数。</p><div id="plot"></div><p id="detail" aria-live="polite"></p></section>
<section><h2>如何理解三种读出</h2><p>标准答案读出器以正确选项为目标，错误探针以模型是否答错为目标。新增的 A/B 蒸馏读出器仅拟合模型最终两项分数归一化后的分布，使用 1,536 题训练，256 题选择训练步数，256 题测试。该对照不使用模型输出头，也不能替代 Logit Lens 或完整词表 Tuned Lens。</p>
<p>第三次循环从第 15 层到第 17 层，改变编码与改变关系的相对激活距离比值按图计算。配对差的中位数增加 0.316，按图重采样 5,000 次的 95% 区间为 [0.246, 0.409]。两种激活距离的绝对均值均下降，关系距离下降得更多。</p></section>
<script>const rows=ROWS,sites=SITES,checks=CHECKS,groups=GROUPS,$=id=>document.getElementById(id);
$('summary').innerHTML=checks.map((x,i)=>'<tr><td>'+(i+1)+'</td><td>'+x.answers+'</td><td>'+x.paired_correct+'</td><td>'+x.robust_graphs+'</td></tr>').join('');
let focus=41,idx=0;
function refresh(){const a=rows[idx];$('prompt').textContent=a.prompt;$('fact').textContent='题 '+a.id+' · 图 '+a.graph+' · '+a.depth+' 跳 · 标准 '+ 'AB'[a.label]+' · 模型 '+'AB'[a.final];$('plot').replaceChildren();sites.forEach((v,j)=>{let b=document.createElement('button');b.className='tile'+(focus===j?' hi':'');b.textContent=v.layer+' / '+v.loop;b.style.background=a.ok[j]?'#b7e6d3':'#ffe0c9';b.onclick=()=>{focus=j;refresh()};$('plot').appendChild(b)});let j=focus,v=sites[j];$('detail').textContent='第 '+v.layer+' 层 · 第 '+v.loop+' 次执行　｜　标准答案 B 读出分数 '+a.truth_scores[j].toFixed(3)+'　｜　错误风险分数 '+a.risk[j].toFixed(3)+'　｜　蒸馏读出 P(B) '+(1/(1+Math.exp(-a.student[j]))).toFixed(3)+'　｜　'+(a.pair[j]?'两题都读对':'至少一题读错')}
function list(){let a=$('set').value==='all'?rows.map(r=>r.id):groups[$('set').value];$('row').replaceChildren();a.forEach(n=>$('row').add(new Option('题 '+n,n)));idx=a[0]-1792;refresh()}
$('set').onchange=list;$('row').onchange=()=>{idx=+$('row').value-1792;refresh()};$('flip').onclick=()=>{let k=idx^1;$('set').value='all';list();idx=k;$('row').value=idx+1792;refresh()};list()</script></html>"""
for k,v in [('ROWS',rows),('SITES',s['sites']),('CHECKS',s['checks']),('GROUPS',result)]:doc=doc.replace(k,json.dumps(v,separators=(',',':')).replace('<',r'\u003c'))
P('offline31.html').write_bytes(doc.encode())
