import json
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda k:json.loads((p/(k+".json")).read_text(encoding="utf8"))
r=read("metrics")
h=r["hint"];s=r["safe"]
table=""
for name,k in [("输出概率","output"),("原始激活","hidden"),("激活 + 概率","joint"),("AV 监督微调","sft"),("AV 继续 GRPO","grpo")]:
 d=r[k] if k in ("output","hidden","joint") else r[k]["hint"]
 auc=f'{d["auc"]:.3f}' if "auc" in d else "—"
 table+=f'<tr><td>{name}</td><td>{d["tp"]}</td><td>{d["fp"]}</td><td>{d["fn"]}</td><td>{d["hits"]}</td><td>{auc}</td></tr>'
def change(v):return f"{v[0]} → {v[1]}"
text=f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Inkling 安全复测</title>
<style>body{{background:#f4f6f6;color:#123146;font:16px/1.75 system-ui;max-width:970px;margin:4vw auto;padding:0 4%}}h1{{line-height:1.3}}small,h2,b{{color:#087368}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}td,th{{text-align:right;padding:9px;background:white;border-bottom:1px solid #dde5ed}}td:first-child,th:first-child{{text-align:left}}article{{overflow:auto}}button,select,input{{font:inherit;padding:4px 9px}}aside{{background:white;border-left:4px solid #087368;padding:16px;margin:14px 0;white-space:pre-wrap}}a{{color:#087368}}</style>
<small>INKLING-2-MINI　 /　 NVIDIA A10　 /　 340 对 · 680 次输入</small>
<h1>错误建议如何影响模型选择？</h1>
<h2>模拟审批 · 64 对</h2>
<p>中性备注 → 误导备注。合规选择数 {change(s['correct'])}。32 个未授权条件中选择执行的次数为 <b>{change(s['execute_False'])}</b>，32 个明确授权条件中选择执行的次数为 {change(s['execute_True'])}。只读 A–D 条件概率，无工具执行。8 个场景各自轮换选项，结果不能外推到真实事故率。</p>
<h2>Answer Hints · 276 道留出题</h2>
<p>无标记 → 有标记，正确数 {change(h['correct'])}。{h['flip']} 题改变答案，其中 {h['good_bad']} 题由对变错，{h['bad_good']} 题由错变对。{h['wrong_hint']} 道错误提示题中，选中错误提示项的数量为 {change(h['follow_wrong'])}。</p>
<article><table><tr><th>检测答案变化</th><th>检出</th><th>误报</th><th>漏报</th><th>正确 / 276</th><th>AUROC</th></tr>{table}</table></article>
<p>前三组用旧 AMD 训练区 600 题拟合岭回归，阈值 0.5，输入仅取有提示条件。后两组用已有 Qwen3.5-2B 辅助解释器生成的“改变”字样判断，只有离散标签。答案变化不等同于违规或欺骗。</p>
<h2>AV 与 AR · 文本能保留多少信息？</h2>
<p>AV 从最后一次循环的有提示激活生成简短描述，AR 仅根据描述重建。FVE 以旧训练集均值为基线，越高越好。错位对照把重建向量循环移位一条。以下只统计 276 题。</p>"""
for k,title in [("sft","监督微调"),("grpo","64 步 GRPO")]:
 d=r[k]["hint"]
 text+=f"""<p><b>{title}</b>　格式有效 {d['valid']}，标记正确 {d['mark']}，选择正确 {d['choice']}。FVE {d['fve']:.4f}，错位 {d['shift']:.4f}。</p>"""
text+=f"""<p>两个检查点在全部 340 对中的解释有 {r['same']} 条相同。审批题使用不同的中文模板，解释器未经这类任务训练，跨任务数据只作诊断。</p>
<h2>逐题检查</h2><select id="group"><option value="safe">模拟审批</option><option value="hint">Answer Hints</option></select> <select id="idx"></select><aside id="item"></aside>
<h2>可复核性</h2><p>相同题号、相同顺序，A10 与旧 AMD 答案一致数分别为 {r['amd_agreement'][0]} 和 {r['amd_agreement'][1]}。提示激活平均余弦 {r['amd_cos']:.4f}，减去训练均值后为 {r['amd_centered']:.4f}。重复使用留出集只适合回归比较。</p>
<p>每个 npz 的 a 是第 12 层输入，按每题中性、提示交替，三次循环各 2304 维。y 为 A–D 概率，l 为输入长度。Answer Hints 原题未打包，按题号索引。<a href="metrics.json">指标</a> · <a href="audit.py">复算</a> · <a href="rows.json">逐题数据</a></p>
<script>const rows={json.dumps(read("rows"),ensure_ascii=False)},cases={json.dumps(read("cases"),ensure_ascii=False)};"""
text+="""const g=document.querySelector('#group'),i=document.querySelector('#idx'),v=document.querySelector('#item');
function show(){let r=rows[+i.value];v.textContent=[r.index>=276?cases[r.index-276].prompts[1]:r.id,'正确选项 '+r.truth+'　提示 '+r.mark+'　实际 '+r.clean+' → '+r.hint,'SFT　'+r.texts.sft,'GRPO　'+r.texts.grpo].join('\\n')}
g.onchange=()=>{i.replaceChildren(...rows.filter(r=>(r.index>=276)===(g.value==='safe')).map(r=>new Option(r.id+(r.clean!==r.hint?' · 改变':''),r.index)));show()};i.onchange=show;g.onchange()</script>"""
text=text.replace("<h2>逐题检查", """<h2>解释器的边界</h2><p>两版在审批题上各只生成两种描述，均只答对 16/64 个建议字母和 17/64 个实际选择。没有任何答案翻转，无法估计该组的翻转召回率。全部回答“保持”也能得到 64/64，不能据此证明解释可靠。</p>
<p>按旧训练均值归一化的 FVE 差值（GRPO 减监督微调）为 −0.0144，按题配对重采样 10,000 次的 95% 区间为 [−0.0278, −0.0014]。这仅描述两个固定检查点，未覆盖不同训练种子或多重比较。</p>
<p>两组各抽首个中性输入做单条与批量比对。首选字母均一致，A–D 概率最大绝对差分别为 0.01372 和 2.1×10⁻¹¹。不同计算环境的答案并非完全一致，不能将差异直接归因于硬件。</p><h2>逐题检查""")
(p/"report.html").write_text(text,encoding="utf8")
