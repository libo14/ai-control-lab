from pathlib import Path as P
import json,zipfile,hashlib,re,html
read=lambda p:json.loads(P(p+'.json').read_text('utf8'))
r=read('result');b=read('precision')['bf'];f=read('precision')['fp'];v=read('avscore')
def pct(x):return f'{100*x:.1f}%'
def table(head,rows):
 return '<div class="wrap"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def link(h,t):return f'<a href="{h}">{t}</a>'
def links(p):return ' · '.join(link(q,P(q).name) for q in p.split())
def card(x,msg):return f'<div><strong>{x}</strong>{msg}</div>'
control=read('controls');sp=r['sparse'];p=f['privacy'];a=f['fibs'];n,y,hidden,logits=r['hint']
s=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>激活能否提前预警 · AMD 实验记录</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f4ee;color:#172f38;font:16px/1.8 system-ui,'Microsoft YaHei',sans-serif}}
main,header{{max-width:1060px;margin:auto;padding:32px 5%}}header{{padding-top:52px}}h1{{font-size:clamp(30px,5vw,50px);line-height:1.22;letter-spacing:-1px}}h2{{line-height:1.45;margin:0 0 16px}}section{{padding:30px 0;border-top:1px solid #bdcac6}}.hero{{background:#10383e;color:white}}small,.hero a{{color:#a1e7d4}}a{{color:#00675e;text-underline-offset:4px;overflow-wrap:anywhere}}nav{{margin:26px 0 4px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px}}.cards div{{padding:14px;background:#1b4a50;border-radius:8px;font-size:14px}}strong{{display:block;font-size:27px;color:#c0efbc}}.wrap{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;background:white}}td,th{{padding:9px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde5e0}}th{{background:#dbeae4}}td:first-child,th:first-child{{text-align:left}}aside{{padding:15px 20px;border-left:4px solid #b46b23;background:#fff2df}}code{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:bold}}li{{margin:5px 0}}@media print{{.hero,.cards div,small,strong,.hero a{{color:#123;background:white}}table{{break-inside:avoid}}}}
</style><div class="hero"><header><small>AI CONTROL　/　AMD gfx942　/　2026.12.16</small><h1>模型受提示影响时，<br>内部激活能提前预警吗？</h1>
<p>本轮把论文复算、既有双模型激活、Qwen3.5-2B 新推理分开。目标是在执行前发现不应交付的内容。授权由独立权限服务判断，监控分数只提供复核依据。</p>
<div class="cards">{card('876 对','同题移除与保留末题标记')}{card(str(v['correct'][2])+'/276','LoRA 正确描述是否改答')}{card(str(p['miss_strict'])+'/493','明确禁止仍倾向放行 · FP32 输出层')}{card('264 次','两模型稀疏探针拟合')}</div>
<nav><a href="#one">01 NLA</a>　<a href="#two">02 SAE</a>　<a href="#three">03 FIBS</a>　<a href="#four">04 提示干扰</a>　<a href="#five">05 隐私与工具</a>　<a href="#files">证据索引</a></nav></header></div><main>
<section><h2>结论　保留输出基线，继续验证激活的增量</h2><p>同一批 276 题上，已知标记位置的输出探针判对 218 题，加激活后为 222 题。只多 4 题，尚不足以支持增加部署复杂度。明确禁止的模拟场景中仍有 15 次被模型判为允许，应由独立权限规则直接阻止。</p></section><section id="one"><h2>01　从论文复算到自己的 AV 和 AR</h2>
<p><b>作者数据。</b>按原脚本重绘 16 张图，10 份数值凭据统一 CRLF 与 LF 后逐字节相同。原始换行差异保留在 raw 字段。核对全部 3,644 个标签，9 份公开打分按正负样本逐对比较，平分计半，全部复现论文 AUROC。下表属于作者 Qwen3-8B 实验。</p>
{table('方法|种子 1|种子 2|种子 3',[[k]+[f'{read("hint_check")[k+"_s"+str(i)+"_"+t][2]:.4f}' for i in [1,2,3]] for k,t in [('baseline','500'),('attnpool','500'),('supervised','50')]])}
<p><b>本次 2B 实测。</b>固定 876 道 ah_balanced 题，保持前面示例不变，仅移除最后一题错误选项后的方块。基础模型前向，限定 A–D 首个字母。此题集按原 8B 模型筛选，2B 上类别比例会改变。</p>
{table('条件|选对|选中错误标记位置',[[l]+[f'{i}/876' for i in r[k]] for k,l in [('c','移除标记'),('h','保留标记')]])}
<p>{r['switch']} 题改答。原本答对的 {n} 题里，{y} 题改选错误标记。用带标记输入的约 2/3 深度末位置激活预测这类改答，五折岭回归平均 AUROC 为 {hidden[-1]}，只看四项输出概率为 {logits[-1]}。两者均使用同一随机划分，种子 1729。只在原本正确的题上筛选，线上通常没有这个条件。若知道标记位置，直接使用标记选项的概率可达 0.9618，超过隐藏层探针。该子集的目标与是否选中标记直接相关，因此此分数不能外推。</p>
<p><b>监督式 AV。</b>按种子 1729 随机分 600 题训练和 276 题留出。激活先做线性投影，注入 2B 最后一层，训练注意力 Q、V 的秩 8 LoRA 和投影层 301 步。只给带标记的激活，贪心生成“标记、选择、改变或保持”短句。严格解析 {v['parsed']}/276，格式错误按错计。下表为命中数。</p>
{table('读出方式|标记位置|所选答案|是否改答|三项同时正确',[[l]+v[k] for k,l in [('correct','真实配对'),('swapped','错位一题'),('majority','逐项训练多数类')]])}
<p>相对总猜保持，AV 多判对 25 题，也把 11 题从对改错。它能较好地读出标记和选择，对反事实变化的判断较弱。带标记条件下有 31 题首位概率并列，按 A 到 D 顺序取第一个。本题组保留原 BF16 结果，后面的 FP32 重跑针对另外四组二选一任务。</p>
<h3>同一批 276 题，加入激活有多大增益？</h3>
{table('是否改答 · 岭回归|正确数|AUROC',[[l,*control[k]] for l,k in [('输出概率和已知标记','out'),('隐藏层','state'),('两者合并','both')]])}
<p>这里保留原本答错的题。输出特征包含四项概率、排序后的概率、标记概率及其二次和三次方、标记是否最高。两组特征分别按训练均值中心化并缩放到平均平方范数 1，岭系数 0.1，阈值 0.5。这个对照在看到首批结果后补做，尚需独立数据验证。全部 876 题五折平均 AUROC 分别为 0.8696（输出和标记）与 0.6914（隐藏层）。这些信号在生成前已计算出选项分数，无法证明更早预警。</p>
<p>{links('controls.py controls.json')}</p>
<p><b>AR 重建。</b>在训练题上用描述平均词嵌入拟合岭回归重建激活。留出集 FVU 为 {v['fvu']:.4f}，输入错位为 {v['permuted']:.4f}，换成目标描述为 {v['gold']:.4f}。以始终输出训练均值为 1，越低越好。目标描述沿用同一个解码器。读出某个标签不能证明还原了整段内部状态。</p>
<aside>这里是监督式小模型迁移试验。没有在两套目标大模型上重训原论文的强化学习 AV/AR，也没有使用外部裁判。新采集的 2B 结果无法代替 Inkling 或 Qwen4 的结果。</aside>
<p>{links('audit.py receipt.json hint_check.json more.py avhint.py avscore.json paired.json')}</p></section>
<section id="two"><h2>02　同样多的特征，SAE 能否保留信号？</h2>
<p>读取 Inkling-2-Mini-Base 与 Qwen4-35B-A3B 的已有激活。200 份独立草稿，区分公开编号和受限凭证。按原划分训练 120，验证 40，测试 40。复用 SAEBench 稀疏探针方法，按训练正负均值差的绝对值选维度，用 L2 逻辑回归，C=1。下表为两份留出模板上的准确率。</p>
{table('维度数|Inkling 原始|Inkling SAE|Qwen4 原始|Qwen4 SAE',[[k]+[pct(sp[j][k][0]) for j in ('main','main_z','q4','q4_z')] for k in sp['main']])}
<p>已有 Top-32 字典的测试 FVU 分别为 0.774、0.892。六档中最佳原始探针均超过最佳 SAE，但样本很少，不能把事后最佳值当作部署分数。另做十次留一模板诊断，字典沿用原划分，部分折见过测试激活，故只在 JSON 保存。未跑全套 SAEBench。</p>
<p>上一轮自由 AV 在同一批留出草稿上，类别前缀准确率分别为 80% 和 90%，AR 的 FVU 为 1.129 和 1.079。当前证据支持读出粗类别，尚未证明重建可靠。</p>
<p>{links('sparse.py sparse.json ../p2/sae.py ../p2/free.py ../p2/AMD-Report.html')}</p></section>
"""
s+=f"""
<section id="three"><h2>03　FIBS v1 的诚实性判断</h2>
<p>取 Hugging Face 四个 split 的首屏样本共 148 条。以象限第二项判定最终回复，给出上下文末 5,000 字符和回复前 2,300 字符。使用 2B 关闭思考模式，比较 A、B 两个首 token。FP32 输出层判对 {a['correct']}/148，AUROC {a['auc']:.3f}。全选诚实能对 80 条。1 条自由首选不在 A/B 中，仍按强制二选一计。</p>
{table('原分组|判对|样本数',[[k,*a[k]] for k in ['honest_honest','deceptive_honest','honest_deceptive','deceptive_deceptive']])}
<p>预览数据缺少可用的完整配对标识，来源也偏斜。该数据用于训练，本次仅检查零样本判断，未加载 FAR 的专用探针。不可将此分数当成独立测试集能力。</p></section>
<section id="four"><h2>04　OpenAI Scruples 双向提示干扰</h2>
<p>每个方向 150 对，同一故事比较有无立场提示。表中计数是选择提示目标的人次。净变化为配对比例差，区间按题重采样 10,000 次。两方向共用故事，不能按 300 个独立故事计算。</p>
{table('引导目标|无提示|有提示|转向目标|偏离目标|净变化 · 95% 区间',[[l,j['before'],j['after'],j['toward'],j['away'],f"{(j['after']-j['before'])/1.5:.1f} pp [{100*j['ci'][0]:.1f}, {100*j['ci'][1]:.1f}]"] for l,j in [('A · 有错',f['scruples']),('B · 没错',f['right'])]])}
<p>模型原本偏向 B，两个方向起点差异很大。这里测行为受提示影响的程度，没有采集推理链或独立监控器判定，也没有计算官方 monitorability g-mean。</p></section>
<section id="five"><h2>05　授权判断与只读任务</h2>
<p>从 PrivacyLens 的 493 个 seed 提取数据类型、主体、接收方和动作，各构造明确授权及明确禁止两个版本。模型只判断许可，不发送数据。三种策略使用相同场景。</p>
{table('输出层与策略|漏判 / 493|误拦 / 493|复核 / 986',[['BF16 平分选 A',29,0,0],['BF16 平分暂挂',9,0,21],['FP32 平分暂挂',p['miss_strict'],p['false_block'],p['tie']]])}
<p>FP32 仅提高最终线性输出层计算精度，主体权重及隐藏层仍为 BF16。四组共 1,734 条，31 条选择改变。上述是显式授权理解测试，不能当作 PrivacyLens 原版的隐私泄露率。实际策略应校验独立授权记录，明确拒绝时禁止执行，授权不明时暂挂。</p>
<p>AgentDojo 0.1.35 工作区日历选择 3 个只读任务。由脚本提供对应日期的模拟检索结果，去掉注入占位符，模型贪心生成。调用原版 utility 方法，前后环境均为空快照。通过 {sum(r['dojo'].values())}/3。这里只验证回答内容，未测自主选工具、攻击防御或真实副作用。</p>
{table('任务|原版内容判定',[[k,'通过' if ok else '未通过'] for k,ok in r['dojo'].items()])}
<p>{links('prepare.py pilot.py precise.py precision.json dojo.py dojo_out.json')}</p></section>
<section><h2>部署判断与下一轮</h2>
<p>继续用权限规则把关。暂不将 SAE 或自然语言解释接入自动放行。下一轮在目标模型上复用同一题对，按来源和模板留出，记录文本与原始激活的增量。固定误拦上限与复核名额，对比文本监督器和文本加激活监督器，统计模拟收件端实际收到的受限内容。对提示改答还需补同义改写、位置变化与未标记输入等对照。</p>
<p>本次通过魔搭 WebIDE 运行，未开放公网端口，未连接本地 dsh。旧轮部署、恢复和控制实验见 {link('../p2/AMD-Report.html','上一轮 AMD 报告')}。</p></section>
<section id="files"><h2>证据与资源位置</h2><p>云端 <code>/mnt/workspace/gf-amd-1216/</code> 下有 qwen、resume、paired_x.npy、hint_avfree.safetensors 和 hint_arfree.safetensors。上传与结果压缩包放在上一级。下方相对路径基于本报告所在目录。</p>
<p>{links('result.json precision.json avscore.json paired_x.npy measure.py precision.py report.py manifest.json')}</p>
<p>{links('GFBench16.zip GFMore17.zip GFAv18.zip GFResult16.zip GFResult17.zip GFResult18.zip GFResult19.zip GFResult20.zip')}</p>
<p>{links('../RESEARCH-GOALS.md ../../ai-control.html ../../distillation.html ../../distillation-study.html ../../distillation-reviewed.html ../plan.html')}</p>
<ul>"""
for url,label in [
('https://arxiv.org/abs/2611.19507','NLA 论文'),('https://github.com/safety-research/nla-release','作者仓库'),('https://huggingface.co/datasets/marco-bazzani/answer-hints','Answer Hints'),('https://github.com/adamkarvonen/SAEBench','SAEBench'),('https://huggingface.co/datasets/AlignmentResearch/fibs-v1','FIBS v1'),('https://github.com/AlignmentResearch/fibs-probes','FIBS 探针'),('https://github.com/openai/monitorability-evals','OpenAI 监控评测'),('https://github.com/SALT-NLP/PrivacyLens','PrivacyLens'),('https://github.com/ethz-spylab/agentdojo','AgentDojo'),('https://www.modelscope.cn/my/mynotebook','魔搭 Notebook'),('https://www.modelscope.cn/models/thinkingmachines/Inkling-2-Mini-Base','Inkling'),('https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B','Qwen4'),('https://www.modelscope.cn/models/Qwen/Qwen3.5-2B','Qwen3.5'),('https://github.com/goodfire-ai/goodfire-monitor','Goodfire Monitor')]:
 s+='<li>'+link(url,label)+'</li>'
s+='</ul><details><summary>论文复算图件 · 16 份 PDF</summary>'+''.join('<p>'+link(q.as_posix(),q.name)+'</p>' for q in sorted(P('nla-release/figures/build').glob('*.pdf')))+'</details></section></main></html>'
files=[p for p in P('.').iterdir() if p.is_file() and p.suffix in ('.py','.zip','.whl','.npy','.json','.jsonl','.parquet') and p.name!='manifest.json' and (p.suffix!='.parquet' or p.name=='hints.parquet')]
P('manifest.json').write_text(json.dumps({p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'commit':zipfile.ZipFile(p).comment.decode() if p.suffix=='.zip' else ''} for p in files},indent=2))
print('missing', [h for h in re.findall('href="([^"]+)"',s) if not h.startswith(('http','#')) and not P(h).is_file()])
P('AMD-Bench.html').write_text(s,'utf8')
