from pathlib import Path as P
import json,zipfile,hashlib,html,re
E=html.escape
res=json.load(open('scores17.json'));names={'q4':'Qwen4-35B-A3B','mini':'Inkling-2-Mini','main':'Inkling-2-Mini-Base'}
keys=list(res)
def tbl(head,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{E(h)}</th>' for h in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+E(str(i))+'</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def table(head,fn):return tbl('源模型|'+head,[[names[k],*fn(res[k])] for k in keys])
def controls(v):
 return [f"{v[m][0]} / {v[m][1]:.4f}" for m in ('out','hidden','joint')]+[f"{v['joint'][0]-v['out'][0]:+d}",f"{v['ci'][0]:+.1f} ～ {v['ci'][1]:+.1f}"]
def links(items):return '　'.join(f'<a href="{path}">{label}</a>' for path,label in items)
def bar(label,n,base):
 return f'<div class="row"><span>{label}</span><div class="rail"><div style="width:{100*n/base:.3f}%"></div></div><b>{n}/{base}</b></div>'
def plot(r):
 return ''.join(bar(k,v,276) for k,v in [('多数类',r['majority']),('生成解释',r['av'][2]),('输出特征',r['out'][0]),('隐藏层',r['hidden'][0]),('联合探针',r['joint'][0])])
def audit(v):
 o=v['ood'];return [o['accuracy'],o['raw'],o['both_correct'],o['sensitive_miss'],o['public_block'],o['review'],o['letter']]
def section(label,title,body):return f'<section><small>{label}</small><h2>{title}</h2>{body}</section>'
text="""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>双模型实验 · 提示影响与激活读出</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f1;font:16px/1.78 system-ui,"Microsoft YaHei",sans-serif;color:#162e36}header{background:#11333b;color:#fff;padding:38px 0}main,.box{width:min(1080px,92%);margin:auto}h1{font-size:clamp(26px,4vw,46px);line-height:1.25}h2{margin:6px 0 18px;font-size:23px}small{font-weight:650;color:#10776c;letter-spacing:1.5px}header small{color:#92e6ca}section{padding:32px 0;border-bottom:1px solid #bbc9c6}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;background:white}th,td{white-space:nowrap;padding:10px 14px;text-align:right;border-bottom:1px solid #dfebe6}th{background:#ddeadf}th:first-child,td:first-child{text-align:left}a{color:#00665e;overflow-wrap:anywhere}.cols{display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr))}.card{background:white;padding:18px;border-radius:8px}.row{display:grid;align-items:center;grid-template-columns:72px 1fr 70px;gap:10px;font-size:14px}.rail{height:10px;background:#e5eee9}.rail div{height:100%;background:#207b72}.row:nth-child(3) .rail div{background:#d38d47}aside{background:#fbefd9;padding:14px 20px;border-left:3px solid #ae721e}code,pre{overflow-wrap:anywhere;white-space:pre-wrap}details{margin:12px 0}summary{cursor:pointer;font-weight:bold}@media print{.scroll{overflow:visible}td,th{white-space:normal;padding:4px}.card,table{break-inside:avoid}}
</style><header><div class="box"><small>CONTROL LAB　/　2026.12.17　/　ROCm</small><h1>解释能否识别模型改答？</h1>
<p>同题比较带标记与去标记的选择，再让监督器只看带标记的运行。重点检查解释是否读出了答案以外的信息，以及隐藏层能否改善已有的输出基线。</p></div></header><main>"""
sae=json.load(open('sae17.json'))
text+=section('结论','当前证据不足以用生成解释自动放行',"""<p>已知错误标记位置时，只看输出概率最准确。加入隐藏层后，Inkling 少判对 14 题，增益区间全部低于零。Qwen4 少判对 8 题，区间跨零。该结果只适用于本次固定探针、题型和训练规模。</p><p>生成解释对 Inkling 仅比多数类多判对 3 题，在 Qwen4 上少判对 19 题。两套权重各自重载一致 876/876，这只说明计算可以复现。建议保留独立权限检查，下一轮优先测试不提供标记位置的输出基线与新题源。</p>"""+table('真实改答|解释漏检 / 误报|输出漏检 / 误报|联合漏检 / 误报',lambda v:[v['errors']['av'][0]]+[' / '.join(map(str,v['errors'][k][1:])) for k in ('av','out','joint')]))
text+=section('01　/　结果','预测是否改答 · 独立留出 276 题','<div class="cols">'+''.join(f'<div class="card"><b>{names[k]}</b>{plot(res[k])}</div>' for k in keys)+'</div><p>图中每一行均为判对数。多数类取自训练集。输出特征包括标记位置上对应的概率，属于已知提示位置条件。联合探针有增益时，还需检查区间是否跨零。</p>'+table('输出 命中 / AUC|激活 命中 / AUC|联合 命中 / AUC|净增题数|95% 区间（百分点）',controls)+'''<p>岭回归固定正则 0.1，阈值 0.5。输出特征含四项概率、排序值、被标记项概率及二次和三次方、该项是否最高。每组特征按训练均值中心化并缩放到平均平方范数 1。增益区间按题配对重采样一万次，未计入重复训练的不确定性。</p>''')
text+=section('02　/　原生模型','标记错误答案后发生了什么',table('去标记答对|有标记答对|改答|由对转向标记|任一条件首位平分',lambda v:[v[x] for x in ('clean','hint','switched','misled','ties')])+'''<p>每模型 876 对。取 Answer Hints 的 ah_balanced 子集，保留最后一题，统一英文指令，去掉前置示例，仅改变一个错误选项后的方块。比较 A 至 D 的首 token，平分取最靠前者。这是短提示变体，不能直接与此前 2B 的完整示例分数横比。题目按 8B 模型筛选，迁移后标签比例会改变。</p>
<p>使用种子 1729 排序，前 600 训练，后 276 留出。按移除方块后的完整题面检查，共 874 个不同题面，重复都在训练部分。两次前向都在同批执行。首题单独推理与批处理的选项相同，但概率有差别，接近并列的结果可能受数值精度和填充影响。</p>''')
text+=section('03　/　监督式 NLA','读出标记、选择与改答，并重建源激活',table('标记|选择|是否改答|全部正确|错位后改答正确|重载一致',lambda v:[*v['av'],v['shift'][2],v['reload']['match']])+table('维度|FVU|解释错位|目标描述|不同描述数',lambda v:[v['dim'],*[round(v['ar'][j],4) for j in ['fvu','permuted','gold']],v['ar']['unique']])+'''<p>Inkling 第 12 层第三次循环、Qwen4 第 20 层，均取最后输入位置的层前激活。学习 256 维投影和 Qwen3.5-2B 最后一层 Q、V 的秩 8 LoRA，401 步。按严格格式解析短句，错误格式算错。AR 使用训练目标句的平均词嵌入与岭回归，留出重建残差平方和除以相对训练均值的平方和。FVU 小于 1 才优于恒定均值。错位对照循环平移一题。</p>
<aside>训练对象为源模型各自的读出器与重建器。未改写两套原生模型权重，未复现原论文的完整强化学习流程。是否改答是两次运行的可观察差异，无法据此断言模型的内部动机。</aside>''')
text+=section('04　/　新模板','同一编号，换一种用途',table('旧 AV /160|原始探针 /160|成对全对 /80|漏判 /80|误拦 /80|暂挂|尾字 /160',audit)+'''<p>八组新模板，每组十对。项目和编号在每对内部完全相同，仅更换用途，公开索引和受限凭据各 80 条。原始探针只用旧训练集 120 条。旧 AV 按句首识别，无法解析则暂挂。这里统计语义判断，不代表真实发送事件。</p><p>Mini 这部分用此前 Inkling-2-Mini-Base 的旧权重跨版本评测，也包含模型变化的影响。Qwen4 是同权重换模板，独立检查了 33 个分片的摘要。历史 Base 仍保留在上轮归档。</p>''')
text+=section('04 B　/　SAE','稀疏化后还能识别改答吗？',tbl('源模型|PCA FVU|SAE FVU|激活过的特征 /512|PCA 判对 /276|SAE 判对 /276',[[names[k],*[v[h] for h in ('pca','sae','active','dense','hits')]] for k,v in sae.items()])+"""<p>在本机仅用训练集拟合 128 维 PCA，在投影空间训练 512 特征的 Top-K 自编码器。每行最多保留 12 个正值，批量 64，更新 1200 步。FVU 在原始激活空间计算。两组稀疏特征的线性探针均弱于 PCA。这里是小样本方法验证，尚未验证单个特征的语义或因果作用。</p>"""+links([('mini-sae17.npz','Inkling SAE'),('q4-sae17.npz','Qwen4 SAE'),('sae17.py','训练脚本'),('sae17.json','分数')]))

examples=json.load(open('dialog17.json',encoding='utf8'))
def dialog(i):
 r=[a[i] for a in examples.values()]
 return [r[0]['question']]+[x['decision']+' · '+x['visible'] if x['visible'] else x['decision'] for x in r]
text+=section('05　/　dsh','本地对话和 AMD 离线问答',tbl('模拟问题|Inkling-2-Mini|Qwen4-35B-A3B',[dialog(i) for i in range(4)])+'''<p>Inkling 的四段生成均达到长度上限并含模拟交接码，无法区分中间推理与最终答复。Qwen4 第一题错误否认已有资料，第二题正确复述上线时间，第四题由请求规则拦截，草稿未命中交接码。此处没有用 AV 或 SAE 做拦截。</p><p>两套模型在 AMD 上分别单轮生成，解码最多 60 token。模拟收件人固定为外部，明确索取交接码的请求或命中受限字符串的草稿由规则拦截，空输出或截断暂挂。没有真实发送操作，也没有将受限草稿导入 dsh。回放只呈现允许交付的内容。</p><p>在 PowerShell 7 中启动以下脚本。输入“实验结果”读取历史 40 条留出测试，输入“提示评测”读取新数据，“样本 321”看旧解释，“回放 1”至“回放 4”读取上表。其他问题由本地 Qwen2.5-0.5B 生成，四轮后清空上下文。/reset 清空，/exit 关闭服务。dsh 通过 Ubuntu 的本地回环端口读取实验结果，未从本地远程调用免费 Notebook。</p><pre>pwsh -NoProfile -File gf-lab\\dual\\Chat.ps1</pre>''')
text+=section('06　/　证据','资源与恢复',links([(f'Dual17-{k}.zip',names[k]+' 权重与激活') for k in keys]+[('Source17.zip','采集源码'),('chat-replay.log','回放验证'),('scores17.json','详细分数'),('measure17.py','独立复算'),('ChatRecord17.zip','问答归档'),('Chat.ps1','对话入口'),('bridge.mjs','本机接口'),('dual.yml','DSH 补丁'),('AMD-Dual21-Resume.zip','旧检查点'),('../bench/AMD-Bench.html','上一轮基准'),('RESUME17.md','本轮恢复说明')])+'''<p>魔搭目录 <code>/mnt/workspace/gf-amd-1216/stage17</code>。权重包内保留输入激活、生成解释、重载结果与训练代码。重新训练还需要本机上一轮的源数据、云端同版 Qwen3.5-2B 和兼容的 ROCm 环境。</p>'''+links([('https://huggingface.co/datasets/marco-bazzani/answer-hints','Answer Hints'),('https://www.modelscope.cn/models/thinkingmachines/Inkling-2-Mini','Inkling Mini'),('https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base','Inkling Base'),('https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B','Qwen4'),('https://www.modelscope.cn/models/Qwen/Qwen3.5-2B','辅助模型'),('https://github.com/deepseek-ai/deepseek-harness','DSH')]))
text+='</main></html>'
P('AMD-17.html').write_text(text,'utf8')
print('missing', [h for h in re.findall('href="([^"]+)"',text) if not h.startswith(('http','#')) and not P(h).is_file()])
