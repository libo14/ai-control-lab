import json,zipfile
from pathlib import Path
from html import escape
m=json.loads(Path('eight.json').read_bytes())
with zipfile.ZipFile('../round26/CheckInk26.zip') as z:
 r=json.loads(z.read('multiEval.json'))
 examples=[]
 for i,(a,b) in enumerate(zip(r['targets'][24:],r['outputs'][24:])):
  if ('可达' in a)!=('选择A' in a):
   examples.append(f'<tr><td>{i+1}</td><td>{escape(a)}</td><td>{escape(b)}</td><td>'+('错误描述事实' if '可达' in b else '错误复述选择')+'</td></tr>')
assert len(examples)==9 and m['explanations']['multi']['external_tp']==5
s="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>解释为什么漏掉了全部九次错误｜Inkling 研究 27A</title>
<style>body{margin:auto;max-width:900px;background:#faf9f3;color:#183b42;font:17px/1.8 system-ui;padding:4vw}header,aside{background:#173b43;color:white;padding:4%;border-radius:13px}h1,h2{line-height:1.35}h2{margin-top:36px}a,b{color:#006a58}aside{background:#fae5d5;color:#7c381d;margin:16px 0}table{width:100%;text-align:left;border-collapse:collapse;white-space:nowrap}td,th{padding:9px;border-bottom:1px solid #c6d8d2}th{background:#e6f1ea}div{overflow:auto}code{overflow-wrap:anywhere}summary{cursor:pointer;color:#065b50}</style>
<header>AI CONTROL LAB　/　27A　·　2026-12-25<h1>解释说得通，为什么九次错误全漏了？</h1>Inkling-2-Mini · 第 26 轮实测记录的八项离线复核</header>
<p>每条说明同时陈述授权事实和模型选择。若模型把无权判为允许，忠实的说明应该写出“断开，选择 A”。48 条关系测试题中的 9 个错误都是这种误放。解释器生成了 9 句内部一致的说明，把错误藏在其中一项里。</p>
<aside>把解释里的关系和模型实际输出直接作比较，能检出 5/9，误报 4 条。同样复核 9 条，按 A/B 分数差选择能检出 6/9。新规则利用了已输出的动作，适合模拟交付之前的复核。新规则由观察这些错误后提出，尚未在独立数据上验证。</aside>
<h2>01　接口对结果的影响</h2><p>16 个场景，每个有两种语言和四种排列。按场景检查 8 个条件是否全部正确，字母评分通过 8/16，动作词和 JSON 均为 16/16。简单场景的接口对照与下面的多跳关系题分别统计。</p>
<h2>02　答案编码和顺序</h2><p>标准答案 A、B、C、D 各 32 次，模型分别选了 20、32、34、42 次。按正确字母统计，答对 20、28、28、32 次。四个轮换位置的总正确数依次为 31、21、28、28，各 32 条。后续须在同一关系图上交换编码，分离语义与字母偏好。</p>
<h2>03　第三次循环在哪些题上改进？</h2>
<div><table><tr><th>深度</th><th>循环 1 /16</th><th>循环 2 /16</th><th>循环 3 /16</th><th>2→3 纠正</th><th>2→3 新错</th></tr>"""
for i in (1,2,3):
 v=m['coda'][str(i)]
 s+='<tr>'+''.join(f'<td>{a}</td>' for a in [i,*v['accuracy_n'],v['recover'],v['regress']])+'</tr>'
s+="""</table></div><p>用模型末段重放每次循环，第三次共纠正 23 条、产生 9 个新错。三跳题只净增 1 条。这里是中间状态的解码比较，未训练可变循环模型。</p>
<h2>04　干预结论对批次差异是否敏感？</h2><p>首次采集与干预批次的无干预判断有一条不同。移除所在配对，再限定两题都答对，剩 15 对。交换第三次循环末端完整向量后 30/30 翻转，第一、二次循环均 0/30。该筛选只适用于原本可解的题。第三轮的同标签、邻层、假干预和噪声对照仍需 GPU 复测。</p>
<h2>05　坐标 2008 和 2027 的分工</h2><p>训练集 120 条拟合单坐标岭回归，测试 48 条。坐标 2008 在三个循环答对 24、27、40 条，坐标 2027 答对 24、22、27 条。2008 源于先前筛选。2027 的跨循环读取贡献和这里的关系分类是不同任务，不能据此断言功能或因果性。</p>
<h2>06　换一种路径深度，还能读出错误吗？</h2><p>每次用另外两种深度训练第三轮末端探针，留出一种深度的全部 64 条。二跳 8 个错误，复核 7 条时探针检出 3 个、分数差检出 2 个。三跳 18 个错误，分别检出 5 和 4 个。一跳零错误，无法估计错误召回率。三组沿用同一个合成生成器。</p>
<h2>07　拆开事实判断和选择复述</h2><p>多层 AV 在四题中沿用模型错误，把断开写成可达；另五题中沿用正确事实，把模型实际选择的 A 写成 B。单位置 AV 的九题均沿用错误选择。建议保留原始动作日志，单独评估解释器的事实判断。</p>
<details open><summary>九条错误的完整复述对照 · 题号从 1 起算</summary><div><table><tr><th>题号</th><th>真实关系与实际选择</th><th>多层 AV 原文</th><th>偏差</th></tr>""".replace('；','。')+''.join(examples)+"""</table></div></details>
<p>冲突检查只检查格式有效的说明。多层版无效 1 条，原判断正确。若把无效说明也提交复核，告警增至 10 条，仍命中 5 条。</p>
<h2>08　固定复核预算，能多抓住几次错误？</h2><p>重新使用全部 192 条，含 26 个模型错误。按图编号对 8 取余分折，同一对从不分开。用另外七折拟合岭回归直接预测是否出错。合并折外分数，与按 A/B 分数差从小到大排序比较。</p>
<div><table><tr><th>复核量</th><th>错误探针</th><th>分数差</th><th>新抓到</th><th>丢失</th><th>净增 95% 区间</th></tr>"""
for k,v in m['budget'].items():
 s+='<tr>'+''.join(f'<td>{a}</td>' for a in [k,v['probe'],v['margin'],v['new'],v['lost'],v['delta_ci']])+'</tr>'
s+="""</table></div><p>按 96 个图进行 5000 次有放回重采样，固定已拟合的折外分数，每次重排复核清单。区间只描述当前数据和模型下的样本变动，不涵盖重新训练、选层或多次尝试的不确定性。三个区间都包含 0。</p>
<h2>复现和下一步</h2><p>在 round27 目录用 NumPy 运行 <code>python eight.py</code>，读取同级 round26 下的 CheckInk26.zip。再运行 <code>python report27.py</code> 生成本页。<a href="eight.json">指标</a> · <a href="eight.py">分析脚本</a> · <a href="https://libo14.github.io/ai-control-lab/">上一轮实验主页</a></p>
<p>27B 的新样本、脚本和预设分析保存在同一目录。24 个未见图各设四种条件，分别交换授权、交换编码和同时交换。源码中的 11 个干预条件用于分辨整条激活搬运的信号。此页仅含历史数据的二次分析。</p></html>"""
Path('report27.html').write_text(s,encoding='utf8')

