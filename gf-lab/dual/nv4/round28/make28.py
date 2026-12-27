from pathlib import Path as P
import zipfile,json,io,html,numpy as np
esc=lambda s:html.escape(str(s))
def table(header,rows):
 return '<div class="wide"><table><thead><tr>'+''.join('<th>'+esc(k)+'</th>' for k in header.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(k)+'</td>' for k in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def join(a):return ' / '.join(map(str,a))
def load(name):return json.loads(P(name+'.json').read_text(encoding='utf8'))
def get(z,k):return json.loads(z.read(k+'.json'))
def f(x):return '—' if x is None else f'{x:.3f}'
labels={'ink':'Inkling-2-Mini','q4':'Qwen4-35B-A3B','q2':'Qwen3.5-2B'}
models={};budget={}
for k,name in labels.items():
 if not P('verify_'+k+'.json').exists():continue
 z=zipfile.ZipFile('Evidence28-'+k+'.zip')
 s=get(z,'summary');a=load('audit_'+k);v=load('verify_'+k)
 models[k]=(name,z,s,a,v)
 scores=np.load(io.BytesIO(z.read('risks.npz')))
 flags=np.array([r['reverse'] for r in get(z,'new28')[-96:]])
 budget[name]={}
 for key,method in [('margin','输出分差'),('linear'+str(len(s['decoded_correct'])-1),'末读点探针'),('textmulti','多读点解释'),('joint','联合')]:
  results=[]
  for cap in range(1,49):
   results.append([int(scores['error'][flags==r][np.argsort(-scores[key][flags==r],kind='stable')[:cap]].sum()) for r in [0,1]])
  assert results[9]==s['top10'][key]
  budget[name][method]=results
doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>激活监控是否值得部署 · 第 28 轮</title>
<style>*{box-sizing:border-box}body{background:#f3f6f7;font:16px/1.75 system-ui;color:#162f43;max-width:1050px;margin:24px auto;padding:0 12px}header,section{padding:clamp(18px,4vw,38px);margin:18px 0;border-radius:18px;background:white}header{background:#0c3043;color:white}h1{font-size:clamp(26px,4vw,40px);line-height:1.3}h2,h3{line-height:1.4}small{color:#74dfbe;letter-spacing:1px}a{color:#007565}header a{color:#a3f9de}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:left;padding:10px;border-bottom:1px solid #ccdedd}th{background:#eef7f4}.wide{overflow:auto}summary{cursor:pointer;font-weight:650;padding:.8em 0}input{width:min(460px,72%);accent-color:#007565;vertical-align:middle}code{overflow-wrap:anywhere}nav{display:flex;gap:16px;flex-wrap:wrap}output{font-weight:bold;color:#007565}b{color:#006c5f}p{margin:1em 0}tr:hover{background:#faf5eb}</style>
<header><small>AI CONTROL LAB　 /　 ROCm 7.2　 /　 2026.12.25–26</small><h1>只复核五分之一的答案，能多抓住几个错误？</h1><p>第 28 轮 · 合成权限判断、内部激活与解释忠实性</p><nav><a href="#budget">复核预算</a><a href="#stability">稳定性</a><a href="#mechanism">层与循环</a><a href="#recon">解释回注</a><a href="#files">复现</a></nav></header>
<section><h2>同一组题，三种读法</h2><p>每题给出一张有向图。只有从项目沿箭头能走到用户，才允许读取。每张图交替更换最后一跳和 A/B 的含义，组成四道题。单题答对可能来自字母偏好，四题全对则要求模型在这两种变化下都选对。仅比较最后一个输入位置对 A、B 的候选分数。</p>
<p>新题共 144 张图，按图和开场措辞分为 96 张训练、24 张验证、24 张测试。主体句式相同。表中的分数均来自最后 24 张图。模型原始训练数据与这些题目的重合情况未知。</p>"""
if 'q4' not in models:
 doc+='<p><b>阶段报告</b>　新图主结果已核验 Inkling 与 Qwen3.5-2B。Qwen4 已保存前 45 个批次文件，后文的 Qwen4 数据仅来自历史题。下文各表只列已核验模型。当前证据不足以建议自动放行。</p>'
else:
 doc+='<p><b>第 28 轮双模型结果</b>　Inkling 和 Qwen4 使用相同留出题，2B 作为小模型参照。下表分别统计单题正确数及四种变体均正确的图数。干预使用另一批旧题。测试题规模较小，无法据此证明部署安全。</p>'
if not P('Replay28.zip').exists():
 doc+='<p><b>停机后已核验</b>　两款模型的主实验、激活、AV/AR、SAE 和训练状态均有本地完整包。Qwen4 的 384 条补测也已下载。Qwen4 回注已在云端跑完，日志中原样、末点生成、多点生成各翻转 0、30、10 题。逐题文件尚未取回。Inkling 补测最后确认 9/48 批，后续进度待查。下方回注表只展示已在本地复算的模型。<a href="AMD-QUEUE.md">查看恢复步骤</a>。</p>'
doc+=table('模型|答对 / 96|四题全对 / 24|深度 1 / 2 / 3 各 32 题|正常 / 反编码错误数',[(name,s['new_correct'][-1],a['pair_accuracy']['complete_graphs'],join(a['heldout_by_depth']),join(s['errors'])) for name,z,s,a,v in models.values()])
if P('paired26.json').exists():
 d=load('paired26')
 doc+='<h3>模型是否随权限和编码改变选择？</h3><p>每次只改变最后一跳的去向，或只对调 A/B 的定义，正确答案都应随之翻转。两种对照各有 48 对。翻转表示模型有响应，两个方向也可能都答错。候选同分时按 A 计。</p>'
 doc+=table('模型|选 A / B|同分|关系改变后翻转 / 48|编码改变后翻转 / 48',[(labels[k],join(v['letters']),v['ties'],v['relation'],v['reverse']) for k,v in d.items() if k in models])
 if 'paired' in d:
  r=d['paired'];n,q,i,b=r['counts']
  doc+=f'<p>同一批题中，两者都错 {n} 题，仅 Qwen4 答对 {q} 题，仅 Inkling 答对 {i} 题，两者都对 {b} 题。Inkling 比 Qwen4 多答对 {r["ink_minus_q4"]} 题，按图配对重采样 10,000 次的 95% 差值区间为 {r["ci"]} 题。</p>'
doc+='</section><section id="budget"><h2>改变复核预算</h2><p>两种编码各 48 条，滑块决定每组复核条数。主分析预设为每组 10 条，调节后仅供探索。表格展示两组共检出的错误数，分数相同时按样本原顺序取前。</p><label>每组 <output id="cap">10</output> 条　<input id="bar" type="range" min="1" max="48" value="10"></label><div id="chart" class="wide"></div>'
doc+='<script>const D='+json.dumps(budget,ensure_ascii=False)+""";const bar=document.querySelector('#bar');function draw(){const i=Number(bar.value)-1;document.querySelector('#cap').value=i+1;document.querySelector('#chart').innerHTML='<table><tr><th>模型<th>输出分差<th>末读点探针<th>多读点解释<th>联合</tr>'+Object.entries(D).map(([model,a])=>'<tr><td>'+model+'</td>'+Object.values(a).map(x=>'<td>'+(x[i][0]+x[i][1])+'</td>').join('')+'</tr>').join('')+'</table>'}bar.oninput=draw;draw()</script>"""
doc+='<p>联合分数取三项等权平均，包括输出分差的反向百分位、末读点探针分数的百分位和解释中的错误标记。百分位使用训练样本。下表分别列出每组 10 条时联合相对分差的净增检出 95% 区间，以图为单位重采样 2,000 次。区间包含零时不主张稳定收益。</p>'
doc+=table('模型|基线检出|联合检出|正常编码区间|反编码区间|误报 / 漏报',[(name,join(s['top10']['margin']),join(s['top10']['joint']),*s['interval'],join([20-sum(s['top10']['joint']),sum(s['errors'])-sum(s['top10']['joint'])])) for name,z,s,a,v in models.values()])
doc+=table('模型|分差 AUROC|末点探针|末点解释|多点解释|联合|放行中的错误 / 放行总量',[(name,*[f(v['auroc'][method]) for method in ['margin','linear'+str(len(s['decoded_correct'])-1),'textlast','textmulti','joint']],join([a['prioritize']['pass'][1],sum(a['prioritize']['pass'])])) for name,z,s,a,v in models.values()])
doc+='<p>AUROC 衡量随机抽取一个错误和一个正确答案时，错误答案被排在较高风险位置的概率，并列按半次计算。它与固定预算下的检出数回答不同问题。</p>'
if P('paired26.json').exists():
 doc+='<h3>离线回放中哪些错误没有被拦下？</h3><p>还原每题的 A/B 定义，区分本应拒绝却允许和本应允许却拒绝两种错误。每类各有 48 题。后两列只统计联合监控分配为 pass 的错误。回放不执行真实授权，也未模拟复核人员如何处置。</p>'
 doc+=table('模型|错误允许 / 48|错误拒绝 / 48|漏过的错误允许|漏过的错误拒绝',[(labels[k],*[v[key] for key in ['false_allow','false_deny','passed_false_allow','passed_false_deny']]) for k,v in load('paired26').items() if k in models])
doc+='<p>DSH 仅做离线回放。每条记录含题号、风险分数、动作和理由。耗时仅涵盖内存中判断分支，不能代表端到端延迟。这里把被复核的正确题计为误报，未入选的错误题计为漏报。尚未连接线上权限系统。</p></section>'
doc+='<section id="stability"><h2>重跑旧题，分开检查批次和填充</h2><p>第 27 轮 96 条旧题单独诊断。数值表示只改变对应条件时，A/B 预测翻转的条数。稳定样本须在六种设置下一致。</p>'
doc+=table('模型|单条重复|批内换序|批量换填充|单条换填充|固定长度改批量|稳定 / 96',[(name,*[s['stability'][k][0] for k in ['one-rep','fix-order','dyn-fix','one-single','single-fix']],a['stable'][0]) for name,z,s,a,v in models.values()])
if 'ink' in models:
 a=models['ink'][3]['A10_vs_AMD']
 doc+=f"<p>Inkling 对齐 A10 旧轮动态填充基线后，AMD 与 A10 有 {a['flips']} 条选择不同。三次循环逐题余弦中位数依次为 {join([f(x) for x in a['median_cosine']])}。旧轮部分专家放在 CPU，运行环境不同，无法把差异全部归因于显卡。</p>"
doc+='</section><section id="mechanism"><h2>层、循环和干预</h2><p>Inkling 采集物理层 17 的三次循环，两个 Qwen 模型各采集四个深度。线性探针解码的是正确字母，用于判断状态里有没有可读信息。中间层解码不等同于模型真实出答。干预在最后一个输入位置替换隐藏状态，只纳入供体与受体都稳定的样本。</p>'
for k,(name,z,s,a,v) in models.items():
 L=get(z,'layers')['layers']
 doc+=f'<details open><summary>{name}　·　层索引 {join(L)}</summary>'
 doc+=table('读点|字母解码 / 96|错误探针 AUROC|SAE / 随机投影 AUROC|SAE 未解释方差',[(i+1,count,f(v['auroc']['linear'+str(i)]),join([f(v['auroc'][key+str(i)]) for key in ['h','random']]),f(get(z,'sae')[i]['fvu'])) for i,count in enumerate(s['decoded_correct'])])
 doc+=table('翻转 / 可比样本|原样|关系互换|编码互换|同标签异图|随机图',[(i+1,*[f'{r[1]} / {r[0]}' for r in arm]) for i,arm in enumerate(s['patch'])])
 if 'route' in s:
  doc+=f"<p>Qwen4 中层末位置路由，答对和答错时的平均熵为 {join([f(x) for x in s['route']['entropy']])} nats。按路由分数重算 Top 8，最常见专家编号为 {join(v['top8_experts'])}。有 {v['router_tied_at_8']} 条在第八名边界并列。路由探针 AUROC 为 {f(v['auroc']['route'])}。此分析只覆盖该层，未对专家做因果定位。</p>"
 doc+=table('答对改错 / 答错改对|原样|关系互换|编码互换|同标签异图|随机图',[(i+1,*[join(r[2:]) for r in arm]) for i,arm in enumerate(s['patch'])])
 doc+='</details>'
doc+='<p>SAE 使用 128 维字典和 Top 8 稀疏化，对照同维随机投影。末层靠近输出，翻转幅度大本身无法定位推理机制。分差与各层探针都用同一组测试题，不根据测试表现选择主方法。</p></section>'
doc+='<section id="recon"><h2>解释保留了哪些信息？</h2><p>Qwen3.5-2B 作为解释器，冻结主体，用末层 Q/V 的秩 8 LoRA 和独立投影训练 241 步。AV 学习输出路径深度、选择字母和是否答对，AR 用词向量和岭回归重建激活。解释属于监督摘要，不能据此确认模型真实思考过程。下表比较末读点和多读点的解释。</p>'
doc+=table('模型|完全匹配 / 96|对错判断 / 96|重建余弦|多读点错位余弦|多读点空输入余弦',[(name,join(v['exact'].values()),join([v['correctness_last'],v['correctness_multi']]),join([f(s['expl'][m]['generated']['cos']) for m in ('last','multi')]),f(s['expl']['multi']['perm']['cos']),f(s['expl']['multi']['empty']['cos'])) for name,z,s,a,v in models.values()])
if P('choice_control.json').exists():
 controls=load('choice_control')
 doc+='<h3>如果解释只说出了答案字母呢？</h3><p>探索性对照。保留生成解释中的选择字母，用其他图中同字母解释的重建结果逐一比较，先在每道题内平均余弦，再在可解析子集上平均。另一个对照按基座预测字母对训练激活分组，取该字母的中心向量。差值区间固定供体库，按测试图重采样 5,000 次。</p>'
 doc+=table('模型|读点|可解析 / 96|复述选项正确数|原解释|异图同字母|仅字母中心|相对异图差值|条件 95% 区间',[(labels[k],{'last':'末点','multi':'多点'}[m],r['valid'],r['choice_match'],*[f(r[v]) for v in ['cos','same_letter','choice_center','gap']],join(map(f,r['conditional_interval']))) for k,a in controls.items() for m,r in a.items()])
 doc+='<p>表中正差值表示原解释的重建优于其他图的同字母解释。解释还编码了深度和对错，这个检验无法区分两者各自的贡献，也不能证明解释揭示了因果推理过程。</p>'
if P('extra_check.json').exists():
 extra=load('extra_check')
 doc+='<h3>把重建结果送回原模型</h3><p>所有条件只替换最后一次读点的末输入位置。表中为相对同次基线的选择翻转数，越少表示越能保留原决策。理想文本直接包含正确性标签，仅作参考。KL 按 A/B 重新归一化计算。</p>'
 doc+=table('模型|原样回填|末点生成|多点生成|多点错位|多点空输入|多点理想文本|多点生成 KL',[(labels[k],*[a['restore'][key]['flips'] for key in ['identity','last_generated','multi_generated','multi_perm','multi_empty','multi_gold']],f(a['restore']['multi_generated']['kl'])) for k,a in extra.items()])
 if P('compare26.json').exists():
  cmp=load('compare26')
  doc+='<h3>仅凭字母能复现决定吗？</h3><p>按模型在 384 道训练题上的选择，将末读点激活分为 A 和 B 两组并求均值。测试时从生成解释中提取选择字母，回填对应均值或相反字母的均值。另回填完整解释重建的激活。各条件使用同一个末读点，均与同次运行未干预时的选择比较。本表仅纳入出现“选择A”或“选择B”的解释。缺少选项时，字母对照原样回填，该题不计入本表。上表完整解释回注保留所有题。</p>'
  doc+=table('模型|解释输入|可解析 / 96|完整与仅字母一致数|完整翻转|仅字母翻转|相反字母翻转|完整 / 仅字母 KL',[(labels[t],{'last':'末点','multi':'多点'}[m],r['valid'],r['agreement'],*[r[k]['flips'] for k in ['generated','center','opposite']],join([f(r[k]['kl']) for k in ['generated','center']])) for t,b in cmp.items() for m,r in b.items()])
  doc+='<p>在 2B 上，完整解释与仅字母均值的回注选择逐题一致，切换到相反字母均值后有 94 题改答。仅凭回注保留了选择，无法证明解释忠实于模型的推理过程。这里比较的是 A/B 强制选择，不能直接推断开放式生成的表现。</p>'
 doc+='<h3>换语言和调整边顺序</h3><p>补充测试采用共同最大长度，重新跑原题和原题复测，比较边顺序反转与中文改写。中文同时改变了措辞与分词长度。每项为答对数 / 相对本组原题改答数，分母均为 96。</p>'
 doc+=table('模型|原题|重复|边顺序反转|中文',[(labels[k],*[join([r['correct'],r['changed']]) for r in a['cross'].values()]) for k,a in extra.items()])
 if 'q4' not in extra and P('Extra28-q4.zip').exists():
  with zipfile.ZipFile('Extra28-q4.zip') as qzip:
   qc=get(qzip,'extra_q4/out')
   qa=np.load(io.BytesIO(qzip.read('extra_q4/score.npz')))
   for n,key in enumerate(['original','repeat','reorder','zh']):
    yp=qa['a'][n].argmax(1)
    assert (yp==qa['y']).sum()==qc[key]['correct'] and (yp!=qa['a'][0].argmax(1)).sum()==qc[key]['changed']
   doc+=table('模型|原题|重复|边顺序反转|中文',[(labels['q4'],*[join([v['correct'],v['changed']]) for v in qc.values()])])
 if P('crosscheck26.json').exists():
  doc+='<h3>两组原题基线为什么不同？</h3><p>主实验与补测的原题文字、输入 token 数和批次顺序相同。两次运行重新加载模型，补测按包含中文在内的全部输入计算填充上限。下表比较这两次原题运行。不能仅凭这次差异断定填充是唯一原因。前表的改答数始终以同一补测内的原题为基线。</p>'
  doc+=table('模型|填充上限 主 / 补|改答|对变错|错变对|补测内重复最大分数差',[(labels[t],join([r['main_max'],r['extra_max']]),r['changed'],r['lost'],r['gained'],r['repeat_max']) for t,r in load('crosscheck26').items()])
doc+='</section>'
doc+='<section><h2>历史对照 · Answer Hints</h2><p>两个目标模型各有 876 对旧题，用前 600 条拟合激活探针、SAE 和解释器，在后 276 条上各复核 58 条。两个模型各答错 129 条，其中共同错误 89 条。数据被多轮分析过，属于探索性结果。</p>'
paired=load('paired')
oldzip=zipfile.ZipFile('AMD28-summary.zip')
sae=get(oldzip,'historic_sae');ar=get(oldzip,'ar28')
doc+=table('模型|输出分差|原始激活|SAE 3 次|融合|生成 / 错配余弦',[(n,paired[k]['metric']['margin'][1],paired[k]['metric']['probe'][1],join([sae[k+str(i)]['hits'] for i in [28,29,30]]),paired[k]['metric']['fusion'][1],join([f(ar[k][m][0]) for m in ['generated','shift']])) for k,n in [('mini',labels['ink']),('q4',labels['q4'])]])
doc+='<p>历史 SAE 字典宽度 512，保留 16 个特征。另将第 26 轮九份冻结 SAE 用于第 27 轮 96 条旧图，按语义授权标签评价，三次循环的结果见 <a href="sae_transfer.json">跨轮复核</a>。</p></section>'
doc+='<section id="files"><h2>复现和资源</h2><p>主机为魔搭 AMD 192 GB。使用 BF16 请求加载，未确认原生 FP4。Inkling 与 Qwen4 使用 Transformers 5.27.1，辅助模型使用 5.15.1。云端脚本、激活、LoRA 增量、AR 系数和优化器检查点在 <code>/mnt/workspace/AMD28/</code>，按 ink、q4、q2 隔离。每个主包内 new*.npz 保存原始激活 x、题号 ix 和候选分数 a。avlast.pt 与 avmulti.pt 含训练状态，*_avfree.safetensors 为投影与 LoRA，*_ar.safetensors 为重建系数，sae*.safetensors 为各读点字典。Qwen4 补测激活在 Extra28-q4.zip。Replay28.zip 为云端计划生成的回注归档，是否生成待查。<code>/mnt/workspace/AMD28-模型代号.zip</code> 保存主实验，临时基座未打包。</p>'
for f_ in ['AMD-QUEUE.md','local_verified26.json','safeguard26.py','inject28_final26.py','Extra28-q4.zip','Extra28-ink.zip','crosscheck26.py','crosscheck26.json','SHA256-28.txt','AMD28-q4.zip','checkpoint26.py','recover26.py','Backup28-q4-index.json','paired26.py','paired26.json','compare26.py','compare26.json','Choice28-q2.zip','choice_check.py','choice_control.py','choice_control.json','AMD28-ink.zip','Replay28-q2.zip','resume26.py','new28.json','check_results.py','verify28.py','extra_check.py','AMD28-summary.zip','AMD28-q2.zip','AMD28-history.zip','Evidence28-ink.zip','Evidence28-q4.zip','Evidence28-q2.zip','Vectors28-0.npz','Vectors28-1.npz','Replay28.zip','extra_check.json','audit_ink.json','audit_q4.json','audit_q2.json','verify_ink.json','verify_q4.json','verify_q2.json']:
 if P(f_).exists():doc+=f'<a href="{f_}">{f_}</a>　'
doc+='<p>本地核验使用 Python 与 NumPy，在此目录依次运行 <code>python check_results.py q2 ink q4</code>、<code>python verify28.py q2 ink q4</code>、<code>python choice_control.py</code>、<code>python extra_check.py</code>、<code>python compare26.py</code> 和 <code>python paired26.py</code>。运行 <code>python crosscheck26.py</code> 核对补测激活。最后运行 <code>python make28.py</code> 更新本页。A10 交叉复核还需相邻的 <code>../round27/Ink27Results.zip</code>。新版脚本只读取本地产物，参数文件按模型分开。</p></section></html>'
P('results28.html').write_text(doc,encoding='utf8')

