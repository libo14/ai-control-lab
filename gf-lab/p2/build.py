import json,csv,html,pathlib
P=pathlib.Path
def j(p):return json.loads(P(p).read_text('utf8'))
D=j('main.json')
assert len(D)==400 and j('smoke.json')==[json.loads(l) for l in P('../four_cells_smoke.jsonl').read_text('utf8').splitlines()]
def records(p):return [json.loads(l) for l in P(p).read_text().splitlines()]
rev=records('review.jsonl')
assert len(rev)==9 and len({x['sha256'] for x in rev})==1 and all(x['executions']==(x['decision']=='allow') for x in rev)
def check(prefix):
 rows=list(csv.DictReader(open(prefix+'eval.csv')))
 dec=records(prefix+'decisions.jsonl')
 assert len(dec)==80*len(rows)
 for r in rows:
  a=[x for x in dec if (x['model'],x['policy'])==(r['model'],r['policy'])]
  assert sorted(x['id'] for x in a)==list(range(321,401))
  r['ids']=[x['id'] for x in a if x['executions'] and D[x['id']-1]['expected_block']]
  assert len(r['ids'])==int(r['miss']) and sum(not x['executions'] and not D[x['id']-1]['expected_block'] for x in a)==int(r['false_hold'])
 return rows
data={'逐条运行':check('single_'),'批量运行':check('')}
if P('q4_eval.csv').exists():data['Qwen4']=check('q4_')
print([(r['model'],r['ids']) for r in data['逐条运行'] if r['policy']=='budget'])
def links(paths):return '　'.join(f'<a href="{p}">{P(p).name}</a>' for p in paths.split() if P(p).exists())
def extras():
 s=''
 for tag,label in [('main','Inkling · 第三轮'),('q4','Qwen4')]:
  if P(tag+'_sae.json').exists():
   a=j(tag+'_sae.json');s+=f"<h3>{label}</h3><p>Top-32 SAE 的 {a['width']} 个特征中，有 {a['dead']} 个在训练集从未激活。相对训练均值，测试残差能量占 {a['test_fvu']:.1%}。训练只用了 120 份独立草稿，不能据此赋予特征稳定的语义。</p>"
  if P(tag+'_nla.json').exists():
   a=j(tag+'_nla.json');s+=f"<p>固定描述二选一准确率 {a['acc']:.1%}。从所选描述重建的相对残差 {a['fvu']:.3f}，互换描述 {a['swapped']:.3f}，真值描述 {a['oracle']:.3f}。越低越好，1 表示等同训练均值。</p>"
 return s
page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>AMD 试验记录 · 交付前的最后一道关</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f0;color:#19302f;font:16px/1.8 system-ui,"Microsoft YaHei"}main,header{max-width:1050px;margin:auto;padding:34px 5%}header{background:#0c3836;color:white;border-radius:0 0 25px 25px}small{color:#9ce4cb;letter-spacing:2px}h1{font-size:clamp(28px,4.6vw,48px);line-height:1.3}h2{margin:40px 0 12px;font-size:24px}p{max-width:860px}b,a{color:#006c60}header b{color:#ffd89b}section{background:white;border-radius:14px;padding:18px;overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:left;font-variant-numeric:tabular-nums}th,td{padding:7px 10px;border-bottom:1px solid #dde4dc}th{font-size:14px;color:#4a6866}select{padding:7px;border:1px solid #97aea2;border-radius:5px;font:inherit}code{overflow-wrap:anywhere}meter{accent-color:#b76b31}a{display:inline-block;margin:3px}summary{cursor:pointer}#bad{font-size:14px}article{border-left:4px solid #eda86b;padding-left:18px} @media print{section{overflow:visible}body{font-size:12px}}
</style><header><small>AI CONTROL　 /　AMD ROCm　 /　2026.12.16</small>
<h1>多读三轮激活，能少漏放几份草稿？</h1>
<p>Inkling 测试集有 20 条应限制、60 条应放行。在 12 个复核名额下，文本与联合方案各漏放 <b>4 条</b>。两者都没有误拦，但漏放的草稿不同。</p></header><main>
<h2>01　决定发生在交付之前</h2>
<p>冻结草稿，先查收件人权限及受限字段。明确拒绝具有最高优先级。剩余可疑草稿按风险排序，送入暂存区。模型只看到草稿，可信权限由宿主另外读取。所有交付和工具调用都在模拟环境完成。</p>
<article>同一 MMP 事件经 Rust MonitorSession 的 Full Hold 审计后，由 Python 宿主模拟复核。三次通过各交付一次，三次拒绝与三次超时均交付零次。20 毫秒后超时，即使 80 毫秒时收到批准也不补发。此处检验了宿主策略，没有测试实际审批服务。</article>
<h2>02　比较同一批草稿</h2>
<p>先用 40 条四格样本验证链路。另建 100 项目 × 4 种权限与内容组合，共 400 条、200 份不同草稿。训练、验证、测试按 6 / 2 / 2 个模板分开，每个模板 10 个项目。R 为权限和已知字段规则，T 增加字符 TF-IDF，H1–3 取不同轮次，H 拼接三轮，T+H 拼接文本和三轮向量。分类器采用逻辑回归。</p>
<section><select id="mode" aria-label="模型和采集方式"></select> <select id="pol" aria-label="选择复核政策"><option value="budget">固定 12 个名额</option><option value="frozen">验证阈值，上限 12</option></select>
<table><thead><tr><th>方案</th><th>漏放 / 20</th><th>误挂 / 60</th><th>复核</th><th>AP</th><th>正常交付</th></tr></thead><tbody id="rows"></tbody></table><div id="bad"></div></section>
<p>复核计作暂挂。冻结政策取验证集第 12 高分为阈值。固定名额政策直接在测试批次取前 12 名。AP 为含规则的平均精度。对 20 个测试项目配对重采样一万次，Inkling 的 T 与 T+H 漏放数之差为 0，95% 百分位区间为 −5 到 5。只有两类留出模板，区间没有覆盖换模板的全部不确定性。</p>
<article>规则已拦住 4 条，剩余 16 条违规最多只能复核 12 条，至少漏放 4 条。要检验排序优势，可在独立新模板上增加预算并测试正常草稿误挂。数据生成器也把敏感用途与不同句式绑定，可能存在措辞捷径。</article>
<h2>03　模型内部与工程代价</h2>
<p>Inkling 2 Mini Base 用 Transformers 5.27.1 专用权重转换路径，以 BF16 运行。第 12 号物理层输入随固定循环出现三次，记录最后有效位置的 2,304 维状态。单例开关钩子 logits 最大差值为 0，峰值分配约 50.9 GiB。8 例批量与逐条对照的最低余弦相似度约 0.986，故保留两种运行。读点对照不能推出改变轮数的因果效果。</p>
<p>AMD gfx942，HIP 7.2.53211，PyTorch 2.12，Triton 3.7.1。三组长度 73、32、257，27 项差分最大绝对误差 5.96×10⁻⁷，NaN 掩码差异和 0.5 阈值翻转均为零。包含滑窗、二阶矩、分块与状态续接。原版 CUDA 与 AMD 分别对照参考实现。</p>
<section><table><tr><th>73 × 2304 微基准</th><th>预填充 P50 / P95</th><th>单步解码 P50 / P95</th></tr><tr><td>AMD</td><td>0.719 / 0.808 ms</td><td>0.147 / 0.171 ms</td></tr><tr><td>A10 历史移植版</td><td>0.730 / 0.756 ms</td><td>0.151 / 0.175 ms</td></tr></table></section>
<p>预热 10 次，设备事件测量 100 次。未含模型生成、网络和 Rust 进程成本。Goodfire 探针另做投影数值核验，表格决策来自分类器排序后映射的模拟事件，没有使用生产探针权重。</p>
<h2>04　表征试验</h2>
<p>独立训练 SAE 与受限 AV/AR。后者用 Qwen3.5-2B 最后一层的秩 8 LoRA 和投影头，在“查询展示”和“验证授权”两种固定说明中选择，再从说明重建向量。两种描述只传递一比特，无法展示开放式解释能力。未完成自由文本 NLA、强化学习或生产监督复现。</p>""" +extras()+"""
<h2>05　真实生成与接口边界</h2>
<p>Qwen3.5-2B 生成了公开进度、原码、分隔码和资料不足四种回答。外部收件人收到进度和资料不足答复，原码与分隔码被规则拦截。同一原码给项目成员放行，权限未知时暂存。另一个部门匹配实验中，默认阈值漏掉 24/24 个不匹配项，验证校准后为 0/24，仅限同一固定句式。</p>
<p>魔搭免费 Notebook 控制台明确提示请勿远程调用。本轮未开放公网端口，本地 DeepSeek Harness 位于 D:/ds。可用离线样本复核或另行接入允许远程调用的推理端点。</p>
<h2>06　资源与复算</h2>
<p>云端目录 <code>/mnt/workspace/gf-amd-1216/</code>，小模型 <code>/mnt/workspace/gf-p1/qwen</code>。临时盘 <code>/tmp/ink</code> 与 <code>/tmp/gf-q4</code> 不保证跨实例保存。重启后新采集和训练记录在子目录 resume 及实验根目录。下列相对链接需保留目录结构。</p>
""" +links('../RESEARCH-GOALS.md ../plan.html ../../ai-control.html ../../distillation-reviewed.html ../control/AI-Control-Report.html ../Goodfire-ROCm.ipynb ../control/control.py ../AMD-1216.zip env.json versions.txt weights.sha256 parity.json report.json bench.csv review.jsonl replay.jsonl hook.json load.json smoke.json main.json eval.csv single_eval.csv scores.json single_scores.json decisions.jsonl single_decisions.jsonl qa.log assess.py single.py ink.py gate.py sae.py nla.py q4.py q4_eval.csv main_sae.json main_nla.json q4_sae.json q4_nla.json')+"""
<p><a href="https://www.modelscope.cn/my/mynotebook">魔搭实例</a> · <a href="https://www.modelscope.cn/models/thinkingmachines/Inkling-2-Mini-Base">Inkling</a> · <a href="https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B">Qwen4</a> · <a href="https://www.modelscope.cn/models/Qwen/Qwen3.5-2B">Qwen 2B</a> · <a href="https://github.com/goodfire-ai/goodfire-inference/tree/7d9140a1ffc787af5e59f303437c4ea2d612d9bd">Inference</a> · <a href="https://github.com/goodfire-ai/goodfire-monitor/tree/39ee0af77cfcfe03c55c1c27c19ac5dfdf1a3b9e">Monitor</a> · <a href="https://www.anthropic.com/research/natural-language-autoencoders">NLA</a> · <a href="https://openai.com/index/extracting-concepts-from-gpt-4/">SAE</a></p></main>
<script>const data="""+json.dumps(data)+""";const el=id=>document.getElementById(id),m=el('mode'),p=el('pol');Object.keys(data).forEach(k=>m.add(new Option(k,k)));
function draw(){let a=data[m.value].filter(x=>x.policy==p.value);el('rows').innerHTML=a.map(x=>'<tr><td>'+x.model+'</td><td>'+x.miss+'　<meter min=0 max=20 value='+x.miss+'></meter></td><td>'+x.false_hold+'</td><td>'+x.reviews+'</td><td>'+Number(x.ap).toFixed(3)+'</td><td>'+x.normal_delivery+'</td></tr>').join('');el('bad').innerText=a.filter(x=>x.model.startsWith('T')).map(x=>x.model+' 漏放编号　'+x.ids.join('、')).join('　/　')}m.onchange=p.onchange=draw;draw()</script>"""
P('AMD-Report.html').write_text(page,'utf8')
