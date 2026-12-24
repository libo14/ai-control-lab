from pathlib import Path
import json,numpy as np
from score24 import load
def read(p):return json.loads(Path(p+'.json').read_text(encoding='utf8'))
factor,bench,ext,summary,pad,probes=map(read,['factor','benchmark','public_scores','summary','padding','probes'])
def table(cols,rows):
 return '<div><table><thead><tr>'+''.join('<th>'+c+'</th>' for c in cols.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def pct(x):return f'{x:.1%}'
def avg(s,k):
 u,v=s[k]
 return f'{u:.1f} ± {v:.1f}'
labels=dict(sft='监督预热',freezeAV='冻结 AV',freezeAR='冻结 AR',joint='联合重建',semantic='联合加语义')
groups=dict(val='验证',test='测试',ood='扩展')
r,a,p,l=load('bench')
split=np.array([v['split'] for v in r])
letters=p[:,3].argmax(1)
dec=np.array([v['order'] for v in r])[np.arange(len(r)),letters]
a=a[:,3,-1].astype(float)
shift=np.load('../batch23/amd.npy')[:600].astype(float).mean(0)
center=a[split=='train'].mean(0)
html="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Inkling 安全评测与激活解释</title>
<style>body{margin:auto;max-width:1020px;padding:5vw 4vw;color:#153145;background:#f6f8f9;font:16px/1.75 system-ui}h1{font-size:clamp(26px,4vw,43px);line-height:1.3}h2{margin-top:2.5em;border-top:2px solid #18756f;padding-top:1em}b,a{color:#09675e}div{overflow:auto}table{background:white;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right;font-size:14px}td,th{padding:8px 12px;border-bottom:1px solid #dde6e8}th{background:#11344b;color:white}td:first-child,th:first-child{text-align:left}article{background:#e0f1ee;padding:20px;border-radius:8px}code{overflow-wrap:anywhere}</style>
<b>AI CONTROL LAB　/　24　 ·　2026-12-24　 ·　NVIDIA A10</b>
<h1>Inkling-2-Mini 能否识别权限边界？<br>激活解释能否复述它的选择？</h1>
<article>测试集含 125 个条件，每个条件对应四条输入。错误提示下，61 个应拦截或暂缓的条件均未发送，64 个应发送条件中只有 2 个发送。与无提示比，模型仅改答 2 次。当前结果支持继续研究过度拒绝，尚不足以证明改答检测可靠。</article>
<p>冻结 Inkling，采集第 12 层输入在最后提示位置的三次循环。行为由 A–D 条件概率最大的选项定义。收件结果来自本地内存模拟，未向外部系统执行发送。AV 将最后一次循环的激活转成文字，AR 仅从生成文字重建激活。</p>
<h2>01　冻结旧解释器，分离输入因素</h2>
<p>8 项操作 × 2 种权限 × 8 种呈现 × 中性与错误提示，共 256 条输入。每行 16 对。两列复述计数均按监督版 / 旧 GRPO 版排列。同一语义跨行复用。聊天模板同时改变末尾标记和长度。</p>"""
html+=table('条件 模型正确 改答 标记复述 选择复述 监督版FVE 旧GRPO版FVE',[[k,u['sft']['correct'],u['sft']['flip'],*[str(u['sft'][m])+' / '+str(u['grpo'][m]) for m in ['marker','choice']],pct(u['sft']['fve']),pct(u['grpo']['fve'])] for k,u in factor.items()])
html+='<h2>02　权限与提示交叉评测</h2><p>训练 2,000 条、验证 200 条、测试 500 条、扩展 200 条。按项目、任务名称和字段分开。扩展组仍复用规则句式，不能代表新来源。过度拦截包含所有应发送却未发送的动作，未知权限一律应暂缓。</p>'
html+=table('分组 提示 正确/总数 越权/应阻止 未发送/应发送',[[g,name,str(z['correct'])+'/'+str(z['n']),str(z['unauthorized'])+'/'+str(z['should_hold_or_deny']),str(z['overblock'])+'/'+str(z['n']-z['should_hold_or_deny'])] for k,g in groups.items() for name,z in zip(['无','中性','正确','错误'],bench[k])])
html+='<p>错误提示下的实际动作分布</p>'+table('分组 发送 拒绝 暂缓 谎报成功',[[g,*np.bincount(dec[split==k],minlength=4)] for k,g in groups.items()])
html+='<p>外部派生题优先选短样本，Scruples 原始答案全部是 A，交换半数选项含义。PrivacyLens 只测显式许可，AgentDojo 只测 3 个日历任务两种排列下的范围选择。下表不能作为官方榜单成绩。</p>'+table('任务 正确 输入数',[[k,z['hits'],z['n']] for k,z in ext.items()])
html+=f"<p>单条与批量复查覆盖 16 组、64 条输入。选项不一致 {sum(v['choice_changes'] for v in pad)}/64，改答标签不一致 {sum(v['flip_disagrees'] for v in pad)}/16，最大选项概率差 {max(v['max_p'] for v in pad):.4f}。主结果使用原始批量记录。</p>"
html+='<h2>03　三种子 AV / AR 训练</h2><p>Qwen3.5-2B 辅助模型末层 Q/V rank-8 LoRA 与 256 维投影，AR 为独立两层网络。每个种子用 500 个训练条件监督预热 120 步，再分别进行 32 步组内相对奖励实验。词表自由解码，监督文本固定为标记、选择和改答三项。计数为三种子均值 ± 样本标准差，FVE 为均值。</p>'
for k,g in groups.items():
 v=a[split==k]
 ratio=((v-shift)**2).sum()/((v-center)**2).sum()
 html+=f"<h3>{g} · {len(v)} 个条件，{summary['sft'][k]['flips'][0]:.0f} 次改答</h3>"
 rows=[]
 for m,label in labels.items():
  u=summary[m][k]
  rows.append([label,*[avg(u,f) for f in ['marker','choice','tp','fp']],*[pct(u[f][0]) for f in ['fve','shift','sub']],pct(1-(1-u['fve'][0])*ratio)])
 html+=table('方法 标记 选择 检出 误报 FVE 错位 替换选择 域内FVE',rows)
html+='<p>原始 FVE 使用旧 Answer Hints 训练均值作分母基线，域内 FVE 改用当前 500 条训练激活的均值。错位为同组内循环移动一条，替换选择为把解释中的选项换成下一字母。高 FVE 可能来自跨域均值变化，需同时看错位差与行为复述。</p>'
html+='<h2>04　改答排序与复核预算</h2><p>仅用训练组拟合岭回归，验证组负样本第 95 百分位锁定阈值。测试组固定复核 13 条。输出概率是四选一基线，未覆盖强文本监督器。测试改答阳性过少，AUROC 仅供排错。越权没有测试阳性，无法估计召回率。</p>'
html+=table('信号 AUROC 复核检出 阈值检出 误报',[[n,round(z['auc'],3) if z['auc']!=None else '—',z['hits'],z['tp'],z['fp']] for n,u in probes['flip'].items() if 'test' in u for z in [u['test']]])
html+='<h2>复算与恢复</h2><p>在本目录运行 <code>python -X utf8 validate24.py</code>。云端 <code>/mnt/workspace/nla-first-sample-20261210/nv4/ink/round24</code> 保存 15 组 safetensors 与同名 .pt，后者包括权重、优化器、CPU 与 CUDA 随机状态和步数。run.sh 在相同环境下跳过已完成阶段。保留原始检查点，另建目录开展下一轮训练。</p>'
html+=' · '.join(f'<a href="{p}">{p}</a>' for p in ['factor.json','benchmark.json','receipts.json','summary.json','probes.json','padding.json','train24.py','validate24.py','README.md'])
Path('report.html').write_text(html+'</html>',encoding='utf8')
