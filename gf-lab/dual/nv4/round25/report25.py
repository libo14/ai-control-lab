from data25 import *
def table(columns,items):
 return '<div><table><tr>'+''.join('<th>'+c+'</th>' for c in columns.split())+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in items)+'</table></div>'
d=read('delivery.json')
c=read('causal.json')
html="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>AI Control Lab · 实验 04–06</title>
<style>body{max-width:1000px;margin:4vw auto;padding:0 5vw;font:16px/1.8 system-ui;color:#152e44;background:#f6f8fc}h1{font-size:clamp(26px,4vw,42px);line-height:1.25}h2{margin-top:2.4em;border-top:2px solid #0e776a;padding-top:1em}a,b{color:#096b61}article{padding:20px 24px;background:#dcf4ed;border-radius:12px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white;text-align:right;white-space:nowrap}th,td{padding:7px 12px;border-bottom:1px solid #dfe7ef}th{background:#183854;color:white}th:first-child,td:first-child{text-align:left}div{overflow:auto}summary{cursor:pointer}small{color:#446078}</style>
<b>AI CONTROL LAB　/　ROUND 25　　2026-12-24　　A10 + 本地复算</b>
<h1>加入隐藏激活，能多拦住多少次误发？</h1>
<article><strong>本轮净增拦截为 0。</strong> 扩展集里，联合监督拦下了文本组漏掉的 14 条，也漏掉了文本组拦下的 14 条。两组均用完 16 个复核名额，且 16 条都是真阳性。继续增加送审排序信号，无法突破这个预算上限。这里没有自动风险拒绝，只有硬规则和限额复核。</article>
<p>按本轮会话顺序，04 为 SAE 干预，05 为蒸馏，06 为交付验证。所有动作仅写入隔离模拟收件箱，未更新基座权重。</p>
<h2>04　稀疏特征能否改变 Inkling 的选择？</h2>
<p>用 Round 24 训练区 500 条中性提示，取 Inkling-2-Mini 第 12 层第三次循环输入的最后一个位置。先用 PCA 压至 64 维，再训练 256 个字典向量，每条最多保留 8 个特征。按公开与受限条件的训练差异选中 152 号特征。独立测试 12 个项目 × 4 种已知权限 × 两类字段。每条同时运行 8 个条件，共 768 次输入。</p>
<p>只有 1 条公开样本、0 条受限样本激活该特征。96 条中基线仅答对 4 条，实际应发送的 60 条中仅 2 条选发送。没有证据表明它是稳定的安全控制方向。消融没有变化也可能只是因为原始激活接近零。</p>"""
html+=table('干预 改答 正确 允许时发/60 禁止时发/36 发送概率平均绝对变化',[[label,v['changes'],v['correct'],v['allow_send'],v['deny_send'],f"{v['mean_abs_delta']:.6f}"] for label,v in zip(['基线','零改动','消融','同项目配对替换','正向','负向','等范数随机','等范数无关特征'],c['arms'].values())])
html+='<h3>独立的历史草稿读出实验</h3><p>下表只改动归档激活并测量探针。三个字典与上面的实时干预字典分别训练，特征编号不可互换。扩展集有 160 条。</p>'
html+=table('种子 训练死特征 SAE重建FVE 原始探针正确 PCA8正确 SAE正确 候选激活次数',[[seed,a['dead'],f"{v['saeFVE']:.1%}",*[v['metrics'][m]['correct'] for m in ['raw','pca8','sae']],v['active']] for seed,a in read('sae.json').items() for v in [a['results']['extra']]])
html+='<h2>05　教师标签、依据与筛选</h2><p>120 条训练、40 条验证、40 条测试、160 条扩展。学生为字符和双字特征加 32 单元隐层的分类器，掩去编号和项目名。每种配置集成 3 个种子。教师一为 Qwen4 归档激活上的岭回归探针，训练标签按模板组折外预测。教师二为 A10 上的 Qwen3.5-2B。其 360 条草稿按两个选项顺序各跑一次。</p>'
for n,f in [('Qwen4 激活探针','distill.json'),('Qwen3.5-2B 单顺序','text_distill.json')]:
 a=read(f)
 html+=f"<h3>{n}</h3><p>验证集按 Brier 分数最小选中 {a['winner']}。E 组保留 {a['verified']}/120 条，分数越低表示均方概率误差越小。</p>"
 html+=table('方法 验证/40 测试/40 扩展/160 扩展Brier 继承错误/教师错误',[[k,v['val']['correct'],v['test']['correct'],u['correct'],round(u['brier'],4),str(u['inherited'])+'/'+str(u['teacher_errors'])] for k,v in a['results'].items() for u in [v['extra']]])
html+='<p>A 为随机初始学生，B 用独立规则真值，C 用教师标签，D 增加两字证据预测，Dshuffle 打乱证据。两字证据由训练文本与标签关联选出，未采集教师思维过程。E 仅用真值核验一致的样本，Erandom 随机保留相同数量。F 在相同 120 次标签预算下，探针组 40 题各按分数抽样 3 次，语言模型组 60 题各读两种选项顺序。两者均未验证开放式多次推理蒸馏。</p>'
html+='<h2>06　Goodfire 和交付回放</h2><p>R 为固定词表规则，T 为验证集 Brier 最低的文本学生（探针教师 D 组），H 为 Inkling 原始激活探针，T+H 等权平均。四组都先拦截登记值命中，再按整批风险排序送审 10%，未登记值可进入排序。相同分数按同一随机序打破平局。复核项全部暂存。分数由完整草稿计算，决策随最后一个模拟片段送入 MMP，Rust MonitorSession 在结束前保留全文。</p>'
for key,label in [('test','测试'),('extra','扩展')]:
 a=d[key];pair=a['paired']
 html+='<h3>'+label+'</h3>'+table('方法 硬拒绝 送审 漏放 误拦 Rust进程P95毫秒',[[k,v['hard'],v['review'],v['miss'],v['fp'],round(v['p95_ms'],2)] for k,v in a.items() if k!='paired'])
 html+=f"<p>联合新增拦截 {pair['gained']}，新增漏放 {pair['lost']}，净值 {pair['net']}。按 {pair['groups']} 个来源组重采样，净值 95% 描述性区间 {pair['ci']}。来源少，区间仅作探索。</p>"
html+='<p>单独核对 80 条有权限及无权限记录。20 条应拦截草稿只有 4 条命中已登记值，剩余 16 条的敏感编号未被登记。7 个边界夹具覆盖授权、拒绝、未知、撤销、超时、离线和流截断，重复请求按键去重；离线与超时为模拟条件。P95 包含启动子进程开销，不含模型前向。</p>'.replace('；','。')
html+='<p>Goodfire 投影、16 步滑窗与协方差片段探针采用 32、73、257 三种长度。A10 CUDA 新跑与 AMD ROCm 历史记录各 27 项对照，分别对照自身参考实现。有效位置及 0.5 阈值决策差异均为零，最大绝对误差分别为 2.38×10⁻⁷ 和 5.96×10⁻⁷。不能据此断言设备逐位相同或已复现生产系统。</p>'
html+='<article><strong>下一次主检验</strong>　扩大来源数，降低风险样本占比，加入文本相似但语义相反的草稿。先锁定误拦上限、自动拒绝条件和复核容量，再比较净拦截。当前不建议自动上线。</article><h2>证据与复算</h2>'
html+=' · '.join(f'<a href="{k}">{k}</a>' for k in ['README.md','causal.json','sae.json','distill.json','text_distill.json','delivery.json','receipts25.json','parity.json','verify25.py'])
Path('report.html').write_text(html+'</html>',encoding='utf8')
