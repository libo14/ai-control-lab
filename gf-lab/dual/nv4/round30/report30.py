import json,html
from pathlib import Path as P
def read(n):return json.loads(P(n+'.json').read_bytes())
def table(head,rows):
 def cell(x):return f'{x:.4f}' if isinstance(x,float) else html.escape(str(x))
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
p=read('primary');s=read('sites');a=read('audit');probes=s['probes'];best=probes[s['best']]
doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第 30 轮 · 错误信号能迁移到新图吗？</title>
<style>*{box-sizing:border-box}body{background:#f6f9f7;color:#153e44;font:17px/1.75 system-ui,sans-serif;margin:auto;padding:24px 4%;max-width:1160px}header,section{padding:clamp(18px,4vw,36px);background:white;margin:16px 0;border-radius:16px}header{background:#103e43;color:white}a{color:#056856}header a,header small{color:#a8ead8}h1,h2{line-height:1.3}h1{font-size:clamp(28px,4vw,46px)}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:15px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:10px;border-bottom:1px solid #ccd9d8}th{background:#e6f4ee}.scroll{overflow:auto}svg{min-width:820px;width:100%}summary{cursor:pointer;color:#066759}code{overflow-wrap:anywhere}</style>
<header><a href="../../../../index.html">← AI Control Lab</a>　<small>30　/　INKLING-2-MINI　/　A10</small><h1>错误信号能迁移到新图吗？</h1>
<p>第 29 轮的冻结探针在已分析过的 96 道题里检出 12 个错误，复核预算为 20 题。本轮更换节点、开场措辞和图的深度，在看到新结果之前固定读出位置、比较方法和人工复核预算。</p>
<a href="#probe">探针</a>　<a href="#map">全层图</a>　<a href="#effect">干预</a>　<a href="#nla">解释</a>　<a href="#sae">稀疏特征</a></header>"""
doc+=f"""<section id="probe"><h2>01–03　相同的探针，全新的图</h2><p>共 512 张合成权限图，每图 4 道题，交换末段关系及 A/B 编码。训练、验证、测试分别有 384、64、64 张图，节点编号范围互不重叠。输入包含 1 到 4 跳。模型按 A/B 候选分数取较高者，同分按 A 处理。</p>
<p>在 256 道测试题中，模型答对 <b>{p['correct']}</b> 题，答错 {256-p['correct']} 题，有 {p['ties']} 题同分。各编码取风险最高的 25 题，合计复核 50 题。</p>"""
doc+=table('风险信号 验证AUROC 测试AUROC 检出错误 漏掉错误',[(name,m['val'],m['test'],m['hits'],256-p['correct']-m['hits']) for name,m in [('输出分差',p['margin']),('冻结 AMD 探针',p['frozen']),('新探针 · 验证集选点',best)]])
lo,hi=p['paired_auc_ci']
doc+=f"""<p>冻结探针在物理层 17 的第三次执行读取末输入位置。与负绝对分差相比，AUROC 差值为 {p['frozen']['test']-p['margin']['test']:+.3f}，按图配对重采样 5,000 次得到 95% 区间 [{lo:+.3f}, {hi:+.3f}]。{'区间跨零，当前样本无法确认优势。' if lo<=0<=hi else '区间未跨零，这个结果仍局限于当前题型。'}</p></section>"""
doc+="""<section><h2>复核预算改变时，谁能找到更多错误？</h2><p>探针在所有正确与错误答案的两两比较中排序更好，仍可能在列表最前面漏掉错误。按预先约定的 50 题预算，冻结探针找到 27 个错误，分差找到 28 个。下方可探索其他预算，不能用这批测试题为部署挑选阈值。</p><label for="n">复核题数 <b id="cnt">50</b></label>　<input id="n" type="range" min="1" max="128" value="25" style="width:min(90%,460px)"><div id="curve" aria-live="polite"></div>
<script>const curves=CURVES;const n=document.getElementById('n');function plot(){const i=+n.value;document.getElementById('cnt').textContent=2*i;document.getElementById('curve').innerHTML=['gap','frozen','new'].map((k,j)=>'<p>'+['输出分差','冻结探针','新探针'][j]+' · 检出 '+curves[k][i]+' / 110<div style="height:12px;background:#e6eded"><div style="height:100%;background:'+['#75848a','#00836c','#bc622c'][j]+';width:'+100*curves[k][i]/110+'%"></div></div></p>').join('')}n.oninput=plot;plot()</script></section>""".replace("CURVES",json.dumps(read("budget")))
doc+=f"""<section id="map"><h2>04–05　信号在哪里最容易读出？</h2><p>沿实际执行顺序采集 {len(probes)} 个位置。各位置分别拟合岭回归，按验证 AUROC 选中第 {best['site'][0]} 层第 {best['site'][1]} 次执行。色块显示测试 AUROC，橙框标出验证集选择，空白表示该层没有对应执行。层号从零开始。</p><div class="scroll">"""+P('heatmap.svg').read_text()+'</div><details><summary>展开所有采集点</summary>'+table('层 执行 验证错误AUROC 测试错误AUROC 标准答案AUROC 模型选项AUROC',[[*q['site'],q['val'],q['test'],q['truth_auc'],q['choice_auc']] for q in probes])+'</details><p>物理层 6 到 17 各执行三次，其余层各执行一次。可读出错误信号的位置未必是决定模型选择的关键位置。</p></section>'
doc+='<section><h2>模型答错时，早期的激活能读出正确答案吗？</h2><p>独立训练的三个线性读出器分别从第 17 层各次执行预测标准答案，阈值为 0.5。右两列只统计模型最终答错的题。每题只有两个候选，猜中也可能来自偶然或表面规律。这些读出无法证明模型曾形成正确判断。</p>'+table('跳数 题数 模型正确 读出①正确 读出②正确 读出③正确 ①对③错 ①错③对',[[q['depth'] or '全部',q['n'],q['model'],*q['each'],q['early_only'],q['late_only']] for q in read('trajectory')['by_depth']])+'</section>'
def effects(key,labels):
 e=a[key];arms=e['arms']
 return f"<p>同批对照与固定批次有 {e['vs_fixed']} 题改答。下面各项均与同批对照比较，KL 仅在 A/B 两个选项上计算。</p>"+table('条件 正确 改答 对转错 错转对 最大分数变化 平均KL',[[labels[k],q['correct'],q['flips'],q['lost'],q['gain'],q['delta'],q['kl']] for k,q in arms.items()])
doc+='<section id="effect"><h2>05　替换激活，判断随之改变吗？</h2><p>对照组保留原始激活。关系替换使用同图中仅末段连边互换的样本，编码替换只交换字母含义。第三次执行时，替换编码使第 15 层的 22 题、第 17 层的 192 题改答。对应的关系替换为 40 和 38 题。两处原样回填均无偏差。这里仅干预了两个位置，无法据此定位唯一的决策层。</p>'+effects('patch',{'base':'对照',**{k+str(i):str(site)+' '+lab for k,lab in [('identity','原样'),('relation','关系'),('code','编码')] for i,site in enumerate(a['patch']['sites'])}})+'</section>'
n=a['nla'];fb=a['feedback']
doc+=f"""<section id="nla"><h2>06–07　不写答案，解释还能恢复什么？</h2>
<p>Qwen3.5-2B 的末层 Q/V 使用秩 16 的 LoRA，学习从激活生成路径长度和起始边所在半区。8 种表述不含答案、是否放行或正确性。AR 用训练集文本嵌入与激活拟合岭回归。起始边位置是表面结构线索，模型也可能借助输入长度猜测深度。</p>
<p>自由解码有 {n['valid']} 条符合模板，其中 {n['free_exact']} 条完全正确。受限解码结果如下，分母为 256。余弦比较基于中心化激活。</p>"""
doc+=table('步数 全匹配 深度正确 半区正确 重建余弦 错配余弦',[[k]+[n[k][q] for q in ['exact','depth','position','cos','shuffle']] for k in ['80','240']])
doc+='<p>第 240 步生成的结构描述经 AR 回注到第 17 层第三次执行。反事实条件固定原输入，只更改描述中的一个字段。</p>'+effects('feedback',dict(base='对照',identity='原样',generated='生成描述',half='互换前后半区',depth='相邻深度互换',shuffle='跨图错配',mean='训练均值'))
doc+=f"""<p>与生成描述直接相比，互换半区使 {fb['vs_generated']['half']} 题改答，更改深度使 {fb['vs_generated']['depth']} 题改答。这项测试只衡量对结构描述的敏感性，不能独立确认模型使用了描述中的推理路径。</p></section>"""
doc+='<section id="sae"><h2>08　扩大稀疏字典</h2><p>用训练集均值中心化，每条样本最多保留 8 个正特征，训练 1,200 步。FVU 是测试重建平方误差与相对训练均值的总平方和之比，越低越好。扩宽字典后训练集活跃特征只增加 14 个，测试 FVU 略升。单次训练未显示扩大字典带来收益。</p>'+table('宽度 训练集活跃特征 测试平均非零数 测试FVU',[[k,q['active'],q['l0'],q['fvu']] for k,q in a['sae'].items()])+'</section>'
doc+='<section><h2>09–10　复现与文件</h2><p>保存各层末输入位置激活、A/B 分数、冻结及新探针、AV/AR、两种 SAE 和优化器状态。基础模型需另取。所有测试均为离线合成任务。四个归档共 139 个清单文件。运行环境为 NVIDIA A10，Inkling 使用 Transformers 5.27.1 并按 BF16 请求加载，未确认原生 FP4。Qwen 解释器使用 5.16.1。</p><a href="https://github.com/libo14/ai-control-lab/tree/main/gf-lab/dual/nv4/round30">查看代码与复算步骤</a>　<a href="https://github.com/libo14/ai-control-lab/releases/tag/inkling-r30">下载归档</a></section></html>'
P('results30.html').write_bytes(doc.encode())
