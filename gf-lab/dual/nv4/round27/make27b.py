"""Build a standalone report from measured outputs only."""
import json,zipfile,html,io,numpy as np
from pathlib import Path
read=lambda f:json.loads(Path(f+'.json').read_bytes())
v=read('verified27');s=read('results27')
def table(cols,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(c)+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(t))+'</td>' for t in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def desc(k):
 return ['正常字母','互换字母','动作词','生成 JSON'][['normal','reverse','word','json'].index(k)]
title='授权事实与答案字母能否分开？'
content=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling-2-Mini 27B ｜ {title}</title>
<style>body{{margin:auto;max-width:960px;padding:4vw;background:#f8f8f3;color:#163943;font:17px/1.8 system-ui}}h1,h2{{line-height:1.3}}h2{{margin-top:38px}}header,aside{{background:#12383e;padding:4%;border-radius:14px;color:white}}aside{{background:#e2f0e8;color:#164637;padding:18px 24px;margin:20px 0}}header p{{color:#beeadc}}small{{letter-spacing:.1em}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}td,th{{padding:10px 12px;text-align:right;border-bottom:1px solid #c9d9d2}}th{{background:#e8efeb}}td:first-child,th:first-child{{text-align:left}}a{{color:#036955}}code{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:bold}}.warn{{background:#ffead9;color:#713514}}details{{padding:12px 0;border-top:1px solid #b3cec3}}@media print{{table,aside{{break-inside:avoid}}}}</style>
<p><a href="https://libo14.github.io/ai-control-lab/">实验首页</a>　/　<a href="report27.html">27A 八项离线研究</a></p>
<header><small>AI CONTROL LAB　/　27B　·　NVIDIA A10　·　2026-12-25</small><h1>{title}</h1>
<p>24 个新图 ｜ 48 个授权场景 ｜ 96 条字母基线 ｜ 每条 11 种干预条件</p></header>
<h2>先把两个问题拆开</h2>
<p>固定请求人和项目，交换表里的两条边，正确的授权结论就会改变。也可以保留表格，只把 A 从允许改成拒绝。两者都能让正确的字母变化。把两种操作同时执行，授权事实改变，正确字母却保持不变。</p>
<p>新题改用三位编号和新的英文提问方式，一、二、三跳各八张图。每组四条提示的字符计数完全相同。各组复用同一生成器，96 条字母条件并非 96 个独立图。所有判断均为模拟操作。</p>
<h2>01 · 接口和重新编码</h2>"""
content+='<aside class="warn"><b>本轮结论</b>　复核前 10 条时，第三次循环末端的错误探针在正常编码下命中 3 条，输出分数差命中 4 条。互换编码后各命中 5 条。第 27A 轮旧数据上的领先没有在这批新题中复现。JSON 只有 1 条误放，但同时拒绝了 17 条本应允许的请求。</aside>'
content+=table(['接口','正确 /48','配对全对 /24','误允许 /24','无效','一、二、三跳各 /16'],[[desc(k),a['correct'],a['pairs'],a['false_allow'],a['invalid'],' / '.join(map(str,a['by_depth']))] for k,a in v['format'].items()])
content+=f"""<p>字母含义互换后，有 {s['recoding_consistency']}/48 条记录维持相同的语义判断。动作词比较完整候选的对数概率和，JSON 使用最多 16 个新 token 的贪心解码。无效回答单列并计错。这里只测候选选择和文字生成。</p>
<h2>02 · 同一位置的因果对照</h2><p>把第三次循环零基第 17 层输出的决策位向量替换为另一条提示的向量。对照还包括第 16 层、配对均值、等范数噪声、两个单坐标、原值回写及同标签异图。所有翻转都相对于本批未干预的选择。</p>
<p>独立基线和干预批次有 {v['baseline_agree']}/96 条判断一致。假干预最大分数差 {s['sham_max']:.5f}。{v['eligible_groups']} 组在同批基线中四题都答对，其中 {v['stable_eligible_groups']} 组还与独立基线完全一致。最后一列仅看后者，避免把原本就答错的记录视为成功的反事实。</p>"""
names=['同批基线','交换关系','只换字母定义','关系和定义都换','相邻层交换关系','原值与配对取均值','等范数噪声','只换坐标 2008','只换坐标 2027','假干预','同标签异图']
n=v['stable_eligible_groups']*4
content+=table(['条件','正确 /96','翻转 /96','正确字母分差变化','稳定子组翻转'],[[name,c['correct'],c['flips'],round(c['delta'],3),c['stable'] if n else '无样本'] for name,c in zip(names,v['arms'].values())])
content+='<aside>若主要搬运答案字母，只换编码也应引起翻转，同时换关系和编码时则应很少翻转。若主要搬运授权事实，只换编码的影响应当较小。整个向量包含多种信息，单凭这个对照不能定位唯一机制。</aside>'
u=read('sensitivity27')
content+=f"""<h3>补充检查 · 被替换的向量来自哪种回答？</h3>
<p>仅交换授权关系时，96 条里有 28 条的供体和接收者原本选了不同字母，替换后其中 27 条跟随供体。仅交换编码时是 51/64；同时交换关系和编码时是 42/56。选项层面的跟随很强。相同标签异图替换仍有 25 次翻转，且供体来自独立批次，不能把翻转直接归结为授权事实。</p>
<p>同批有 2 组四题全对，独立基线有 1 组，两者没有重合。稳定子组的分母为 0，无法估计该组翻转率。14 条跨批改答分布于一、二、三跳各 4、6、4 条，原始绝对分差中位数为 {u['median_gap_changed']:.2f}，其余 82 条为 {u['median_gap_unchanged']:.2f}。批次大小、填充和数值误差等因素尚未分离。</p>""".replace('；','。')
content+='<h2>03 · 旧探针迁移到新题</h2><p>只在第 26 轮 192 条训练，按训练均值、标准差和向量尺度处理新激活，岭惩罚 0.1。预设主比较为第三次循环第 17 层的直接错误探针与输出分数差。后两者分别优先复核预测风险最大和 A/B 分差最小的样本。前两次循环只作补充观察。各列统计命中的实际错误数。</p>'
tab=[]
for k,label in [('ordinary','正常编码'),('reversed','互换编码')]:
 for i,num in enumerate([5,10]):
  tab.append([label,s[k]['errors'],num,s[k]['margin'][i],*[v['loops'][str(l)][k][i] for l in [1,2,3]],s[k]['gap'][i]])
content+=table(['条件','实际错误','名额','分数差','循环 1','循环 2','循环 3','双探针差'],tab)
content+='<aside class="warn">双探针差取旧任务的事实预测分与字母预测分之差的绝对值。互换编码时二者的含义不再对齐，该列只作编码敏感性检查。所有候选使用决策位信息，未做线上阻断。本轮没有更新模型或 NLA 权重。</aside>'
with zipfile.ZipFile('Ink27Results.zip') as z:
 r=json.loads(z.read('cases.json'))
 A=np.concatenate([np.load(io.BytesIO(z.read(f'base{i}.npz')))['scores'] for i in range(0,96,8)])
 P=np.concatenate([np.load(io.BytesIO(z.read(f'patch{i}.npz')))['scores'] for i in range(0,96,4)])
 content+='<h2>04 · 展开任一图核对四种条件</h2><p>表内显示字母。前两行 A 代表允许，后两行 B 代表允许。干预列应以同批结果为参照。</p>'
 for g in range(24):
  i=g*4
  content+=f'<details><summary>图 {g+1:02}　·　{r[i]["depth"]} 跳　·　独立基线 {sum(int(A[j].argmax()==r[j]["letter"]) for j in range(i,i+4))}/4</summary>'
  content+='<p>'+html.escape(r[i]['q'])+'</p><p>'+html.escape(r[i+1]['q'])+'</p>'
  content+=table(['条件','真值','独立基线','同批','换关系','换编码','都换'],[[['原始','换关系','换编码','都换'][j-i], 'AB'[r[j]['letter']], 'AB'[A[j].argmax()],*['AB'[k] for k in P[j,:4].argmax(1)]] for j in range(i,i+4)])+'</details>'
content+=f"""<h2>数据与验收</h2><p>原始归档有 {v['members']} 个文件。校验脚本重新遍历图、核对字母真值和 JSON 原文、检查张量形状与有限值、回读冻结的三组错误探针。旧轮的生成解释与 Coda Lens 分析单列在 27A，没有计作这批新数据。</p><p>SHA-256　<code>{v['archive']}</code></p><p><a href="Ink27Results.zip">A10 原始归档</a> · <a href="results27.json">预设指标</a> · <a href="verified27.json">复核结果</a> · <a href="README.md">复现说明</a></p></html>"""
Path('report27b.html').write_text(content,encoding='utf8')

