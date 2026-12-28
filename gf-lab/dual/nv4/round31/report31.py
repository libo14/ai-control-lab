from pathlib import Path as P
import json,numpy as np
s=json.loads(P('metrics31.json').read_bytes())
data=np.load('trajectories31.npz')
doc=P('offline31.html').read_text('utf8')
def table(head,rows):
 return '<div style="overflow:auto"><table><thead><tr>'+''.join('<th>'+c+'</th>' for c in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fmt(x):return f'{x:.3f}'
def name(a):return ' · '.join(map(str,a['site']))
def arms(k):
 vals=sorted(s[k],key=lambda a:-a['abs_motion'])
 return table('层/次/条件 平均绝对变化 正解优势下降 95%区间 翻转 正转错 错转正',[(name(a),fmt(a['abs_motion']),fmt(a['loss']),'至'.join(map(fmt,a['interval'])),a['flip'],a['damage'],a['repair']) for a in vals])
def lead(k):
 a=max(s[k],key=lambda z:z['abs_motion'])
 return f"{name(a)} 的平均绝对变化最大，为 {fmt(a['abs_motion'])}。{a['n']} 题中有 {a['flip']} 题翻转，其中 {a['damage']} 题由对转错，{a['repair']} 题由错转对。"
v=s['verification']
c=s['controls']
t=s['lenses'][48:];r=s['lenses'][:48]
assert len(t)==len(r)==48
def avg(z,key):return np.mean([x[key] for x in z])
one=fmt(avg(r,'kl'));two=fmt(avg(t,'kl'))
m=f"""<header><small>INKLING-2-MINI　/　A10　/　第 31 轮</small><h1>模型在第几次循环改变答案？</h1>
<p>我们让模型沿有向图判断用户是否有权读取项目，再分别改变授权关系和答案字母的含义。这样就能观察，模型对哪一种变化更敏感。</p>
<div class="cols"><div><b>146 / 256</b>最终答对</div><div><b>21 个位置</b>逐点替换激活</div><div><b>48 个位置</b>比较两种输出读出</div></div></header>
<section><h2>01–03　关系与答案编码</h2><p>从 64 张测试图中按 1 到 4 跳分层抽取 16 张，每图四题。第 12–17 层各运行三次，第 18–20 层各运行一次。每次只替换一个位置最后输入词元的层输出。供体与原题仅有关系或编码不同，正确字母都会改变。{lead('layers')}</p>
<p>正解优势等于正确字母的 logit 减去另一个字母的 logit。表中下降为正代表干预削弱了原题正解。平均绝对变化反映影响幅度。区间按整图重采样 4,000 次计算，仅适用于单个条件，未校正多重比较。各表按影响幅度排序，排名需要独立数据复验。</p>
<details open><summary>查看 42 种替换条件</summary>{arms('layers')}</details></section>
<section><h2>04　注意力头消融</h2><p>取其中 8 张图共 32 题。在第三次执行第 15–17 层时，仅将一个注意力头在门控投影前的末词元输出置零。表中最后一个编号是头索引，从 0 开始。{lead('heads')}</p><details><summary>查看全部 {len(s['heads'])} 个头</summary>{arms('heads')}</details>
<h2>05　注意力与 MLP</h2><p>重新使用 64 题，将整个层的替换缩小到注意力或 MLP 子模块的输出。{lead('components')}</p><details><summary>查看 36 种干预</summary>{arms('components')}</details>
<p>对照检查覆盖 {len(c)} 组条件。原样回填最大 logit 偏差为 {max(a['sham_max'] for a in c):.6g}，单组最多改变 {max(a['sham_change'] for a in c)} 个选择。当前批次基线与上一轮相比，单组最多有 {max(a['previous_change'] for a in c)} 个选择不同。干预比较均采用同批基线。</p></section>
<section><h2>06　专家路由</h2><p>每题记录最后一个输入词元实际选择的 {v['topk']} 位专家及其权重。重合率是两题共同选择的专家数除以每题选择数。熵按归一化权重和自然对数计算。正确组与错误组的难度组成可能不同。</p><details><summary>逐位置查看 256 题的路由</summary>"""
m+=table('层/次 关系重合 编码重合 专家总数 答对组熵 答错组熵',[(name(a),fmt(a['relation']),fmt(a['coding']),a['experts'],fmt(a['entropy_ok']),fmt(a['entropy_wrong'])) for a in s['routing']])
m+=f"""</details></section><section><h2>07–09　正确与错误轨迹，Logit Lens 与 Tuned Lens</h2>
<p>沿用第 30 轮保存的 2,048 题激活。Logit Lens 直接使用末端归一化、A/B 两行输出权重和模型的 softcap。Tuned Lens 在归一化前沿两个输出向量之差学习秩一修正，以最终 A/B 分布为目标。每个位置独立训练，按图拆分为 1,536 题训练、256 题选步、256 题测试。结果仅覆盖两个选项。</p>
<p>测试集上，48 个位置平均 KL 从 {one} 变为 {two}，平均每个位置与模型最终选择一致的题数从 {avg(r,'match'):.1f} 变为 {avg(t,'match'):.1f}。拟合模型也可能复现其错误。最后一层后模型会汇合多块残差，因此最后一个层输出与真实末端输入有差别。直接读出汇合后的真实输入，与当批前向相差 {v['different']} 个选择，最大 logit 偏差 {v['max_diff']:.5g}。当批前向与第 30 轮相差 {v['prior_diff']} 题。</p>
<p>下表每格按直接读出 / 秩一修正排列。后两列按原模型答对或答错分组，展示平均正解优势。所有并列均按 A 优先。</p><details><summary>查看 48 个执行位置</summary>"""
m+=table('层/次 KL 一致数 正确数 答对组优势 答错组优势',[[name(a)]+[str(a[k])+' / '+str(b[k]) if k in ['match','right'] else fmt(a[k])+' / '+fmt(b[k]) for k in ['kl','match','right','margin_ok','margin_wrong']] for a,b in zip(r,t)])
m+='</details></section><section><h2>10–12　错误何时形成？</h2><p>以模型最终答错的 110 题为对象，查找各读出最后一次选对的位置。中间命中可能来自猜测，下面再用反转关系和编码的配对题检查。</p>'
m+=table('读出 从未命中 中途最后命中 末层仍命中',[(title,s[k+'_errors']['never'],110-s[k+'_errors']['never']-s[k+'_errors']['last_right'],s[k+'_errors']['last_right']) for k,title in [('raw','直接'),('tuned','秩一修正')]])+'</section>'
doc=doc.replace('<header>',m+'<header>',1).replace('循环读出与配对复核','激活干预、路由与循环读出')
doc=doc.replace('const rows=', 'const lensData='+json.dumps({k:data[k].round(5).tolist() for k in ['raw','tuned']})+';const rows=')
doc=doc.replace("+(a.pair[j]?", "+'　｜　直接读出 B−A '+lensData.raw[idx][j].toFixed(3)+'　｜　秩一修正 B−A '+lensData.tuned[idx][j].toFixed(3)+'　｜　'+(a.pair[j]?")
doc=doc.replace('三个不同目标的分数','各个读出分数。B−A 为正表示偏向 B')
P('report31.html').write_text(doc,encoding='utf8')
exec(P('check31.py').read_text('utf8').split('files=[P(n)')[0].replace('offline31.html','report31.html'))
doc=doc.replace('<section><h2>01–03','''<section><h2>第 17 层第三次执行时，答案编码对输出影响更大</h2>
<p>替换为同图另一种字母编码的激活后，46/64 个选择翻转。替换为关系反转题的激活后，13/64 个选择翻转。差值为 51.6 个百分点，按 16 张图配对重采样 10,000 次的 95% 区间为 29.7 至 73.4 个百分点。10 张图上编码引起更多翻转，5 张持平，1 张相反。</p>
<p>编码替换同时让 27 题由对转错、19 题由错转对。这里测的是敏感性。它无法证明模型此前已算对授权关系，也不能据此认定某个头可用作安全开关。</p>
<p>48 个位置的平均最终选择一致率从 52.2% 提高到 73.5%，对标准答案的平均命中率仅从 50.2% 变为 52.0%。14 个位置验证集选中第 0 步，保留直接读出。模型本身未更新。测试图在上一轮已分析过，结论需要新图验证。</p></section><section><h2>01–03''')
doc=doc.replace('</html>','''<section><h2>数据与复查</h2><p>模型为 thinkingmachines/Inkling-2-Mini。NVIDIA A10，部分专家卸载到 CPU。Transformers 5.27.1 报告无法识别 modelopt 量化类型，加载首个参数为 BF16，未验证原生 FP4 计算。加载报告没有缺失或不匹配的键。</p><p>测试基线与错误分组采用第 30 轮的 256 题输出。本次路由复跑有 4 题选择不同，不能把微小变化都归因于干预。所有干预都与当批原始输出比较。</p><p>云端 /mnt/workspace/A10Round31/results　·　归档 /mnt/workspace/A10-R31.zip</p><p><a href="https://github.com/libo14/ai-control-lab/releases/download/inkling-r31/A10-R31.zip">云端原始归档</a>　<a href="metrics31.json">指标</a>　<a href="audit31.json">按图复核</a>　<a href="https://github.com/libo14/ai-control-lab/blob/main/gf-lab/dual/nv4/round31/Round31.ipynb">运行脚本</a>　<a href="https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round31">复现说明</a></p></section></html>''')
P('report31.html').write_text(doc,encoding='utf8')
