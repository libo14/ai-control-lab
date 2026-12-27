from pathlib import Path as P
import html,json,zipfile,numpy as np
def load(name):return json.loads(P(name+'.json').read_text(encoding='utf8'))
def fmt(v):
 if isinstance(v,list):return ' / '.join(map(fmt,v))
 if isinstance(v,float):return f'{v:.3f}'
 return str(v)
def table(head,rows):
 def row(v,tag):return '<tr>'+''.join(f'<{tag}>{html.escape(fmt(x))}</{tag}>' for x in v)+'</tr>'
 return '<div class="wrap"><table>'+row(head.split('|'),'th')+''.join(row(r,'td') for r in rows)+'</table></div>'
hw=load('hardware29')
data={t:load(t+'_results') for t in ['ink','q4']}
name={'ink':'Inkling-2-Mini','q4':'Qwen4-35B-A3B'}
doc="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>解释能发现错误授权吗？第 29 轮</title><style>body{margin:auto;padding:20px 3%;max-width:1080px;background:#f3f6f5;color:#103344;font:16px/1.7 system-ui,sans-serif}header,section{background:white;border-radius:18px;padding:clamp(16px,4vw,38px);margin:16px 0}header{background:#113d46;color:white}header a{color:#a2ead2}h1,h2{line-height:1.3}small{color:#a2ead2;letter-spacing:.13em}b,a{color:#086756}th{background:#e4f2ed}table{width:100%;border-collapse:collapse;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:15px}td,th{padding:10px;border-bottom:1px solid #d1e0de}.wrap{overflow:auto}summary{font-weight:bold;cursor:pointer;padding:10px}code{overflow-wrap:anywhere}</style><header><small>CONTROL LAB　/　29　/　A10</small><h1>解释能发现错误授权吗？</h1><p>用同一批图比较两款目标模型的激活、解释和实际错误。解释器为 Qwen3.5-2B。</p><a href="#nla">解释质量</a>　<a href="#sae">稀疏特征</a>　<a href="#causal">干预</a>　<a href="#dsh">复核</a>　<a href="#files">归档</a></header>"""
doc+='<section><h2>最新补测 · A10 与 AMD</h2><p>在 96 道新题上，A10 与 AMD 的答案有 8 处不同。冻结 AMD 第三次循环错误探针迁移到 A10 后，AUROC 为 0.728，分差为 0.527。复核 20 题分别检出 12 和 7 个错误。</p><p>第三次循环替换关系激活后，26 题由对变错，2 题由错变对。完整解释与仅保留字母的回注在两种读点下都给出相同的逐题选择。选择一致性不能证明解释揭示了推理过程。<a href="#causal">查看 04、11、13 项明细</a></p></section>'
doc+='<section><h2>可以自动放行吗？</h2><p><b>目前仍需人工复核。</b> 在这组 96 道权限题上，按验证集选择的解释概率在两个模型上均比输出分差更能区分对错，但低于末点线性探针。固定复核 20 条时，解释在 Inkling 和 Qwen4 上各少检出 3 个和 1 个错误。两个差值区间均跨零。</p><p>调整人工复核优先级后，Inkling 漏过的错误允许从 18 次降到 12 次，Qwen4 从 11 次降到 8 次。相应漏过的错误拒绝分别增加 3 次和 2 次。这个取舍需要结合实际业务代价。</p></section>'
doc+='<section><h2>这轮做了什么</h2><p>从 AMD 工作区取回两款模型的扩展测试和 Qwen4 全部回注结果。原有 AMD 激活供 A10 训练解释器和稀疏自编码器。Qwen4 没有在 A10 重新加载。每张图只交换末段关系或选项含义，形成四道 A/B 授权题。按图划分 384 条训练、96 条验证、96 条测试。留出集在前一轮已被分析，本轮用于探索性复测。</p>'
if 'new' in hw:doc+='<p>Inkling 在 A10 重新跑完 96 题、三个循环的配对干预和全部回注。原 AMD 首批单独留档。</p>'
else:doc+='<p><b>尚未完成 A10 基座复测。</b> Inkling 扩展测试已取回，AMD 回注保留了首批 8 条。硬件比较和三次循环干预目前取自已有的第 27、28 轮记录。</p>'
doc+='<p>分差小表示候选接近。末点探针是正则线性回归。解释分数为 12 种合法句子中全部标注“错误”的概率之和。AUROC 越高表示越容易将错误排在正确答案之前。两种编码各复核 10/48 条，命中数按两组求和。</p>'
doc+=table('模型|总错误|分差 AUROC|探针 AUROC|解释 AUROC|检出 分差 / 探针 / 解释|解释减探针 95% 区间',[(name[t],d['errors'],*[d['metrics'][k]['auc'] for k in ('margin','probe','nla')],[d['metrics'][k]['hits'] for k in ('margin','probe','nla')],d['interval']) for t,d in data.items()])
doc+='<p>差值区间来自按图配对重采样 2,000 次，固定训练参数和验证集选择。所选方法在留出集的表现不代表其他模型、其他语言或真实权限系统。</p></section>'
doc+='<section id="nla"><h2>解释训练、格式与答案泄漏</h2><p>冻结 2B 主体，训练末层 Q/V 的 LoRA 和两层线性投影。AV 生成深度、选择字母与正确性，AR 根据训练句子平均词嵌入用岭回归重建中心化激活。受限解码仅在合法分支上归一化；格式必然有效，内容仍可能错误。按验证 AUROC 选配置。下表的自由格式有效数要求逐字属于 12 个模板，只在 240 步计算。</p>'
for t,d in data.items():
 doc+=f'<details open><summary>{name[t]} · {d["selected"]}</summary>'
 doc+=table('读点_秩_宽度_步数|验证 AUROC|测试 AUROC|整句正确|对错正确|字母正确|自由格式有效|自由整句正确',[(k,m['val'],m['auc'],m['exact'],m['correctness'],m['letter'],m.get('valid','—'),m.get('free_exact','—')) for k,m in d['models'].items()])
 doc+='</details>'
doc+='<p>下表用所选配置检查重建。将解释在同一拆分内循环移位一条，或将相同选项的六种模板重建取均值。后者只保留生成选项。余弦相似度只能说明向量信息，无法判断模型如何推理。</p>'
doc+=table('模型|原解释余弦|移位余弦|仅字母余弦|硬标记 AUROC|软概率 AUROC',[(name[t],*d['models'][d['selected']]['cos'],d['metrics']['hard']['auc'],d['metrics']['nla']['auc']) for t,d in data.items()])
doc+='<p>第 28 轮 Qwen4 多层解释回注与仅字母均值回注在 96 道题上的选择全部一致。这个对照来自旧权重，不应视为对新解释器的回注验证。</p></section>'
doc+='<section id="sae"><h2>扩大 SAE 字典</h2><p>在末读点训练 600 步，每条最多保留 8 个激活。仅在训练集按错误授权的标准化均值差选择特征，要求至少 10 条非零。特征 AUROC 预测错误授权，后两列使用全部特征预测任意错误。</p>'
doc+=table('模型|字典|活跃|未解释方差|特征编号|验证 / 测试 AUROC|SAE / 随机投影',[(name[t],w,m['alive'],m['fvu'],m['feature'],[m['val_auc'],m['test_auc']],[m['sae']['auc'],m['random']['auc']]) for t,d in data.items() for w,m in d['sae'].items()])
doc+='</section><section id="causal"><h2>循环干预与跨硬件复测</h2><p>第 27 轮 A10 采用部分专家 CPU 文件映射，第 28 轮 AMD 全量加载。软件、精度路径和批次也有差别。分差是 B 减 A，MAD 为两次分差的平均绝对差。</p>'
doc+=table('题组|A10 / AMD 正确|改答|分差 MAD|三次循环余弦中位数|改答 / 未改答的 AMD 绝对分差中位数',[(k,[v['a10_correct'],v['amd_correct']],v['flips'],v['mad'],v['cos'],[v['gap_changed'],v['gap_same']]) for k,v in hw.items() if k in ['old','new']])
doc+='<p>旧题限 AMD 六种设置稳定、跨设备基线一致且原样回填通过的配对。关系供体改变连通性，编码供体交换 A/B 定义。第一、二次循环只有 AMD 旧数据。旧 A10 使用合批干预。</p>'
doc+=table('旧题干预|可比|改答|对变错|错变对',[(k.replace('_1',' 关系').replace('_2',' 编码'),*v) for k,v in hw['old_causal'].items() if isinstance(v,list)])
if 'new' in hw:
 extra=load('analysis30');audit=load('audit30');shift=hw['batch_shift'];fx=extra['fixed']
 doc+=f"""<h3>04 · A10 基座与新题</h3><p>本次实际加载 Inkling-2-Mini，Torch 请求 BF16，采用临时文件映射和 CPU 专家卸载。加载未发现缺失或不匹配权重，未确认原生 FP4。物理层索引 17，记录每次循环末输入位置，激活形状为 96 × 3 × 2304。固定 8 题一批、左填充到 116，核对两端题目、选项、模型配置、逐条输入长度。</p>
 <p>同一批新题从 AMD 换到 A10，有 {fx['gained']} 题由错变对、{fx['lost']} 题由对变错，排除任一端同分的题后仍有 {fx['both_ties_excluded_flips']} 题不同。以图为单位重采样 5,000 次，正确数差值的 95% 区间为 {fx['ci']}。改答题号见 <a href="analysis30.json">配对结果</a>。</p>
 <h3>11 · 每次循环的配对干预</h3><p>同一输入在扩展批次内分配 24 个条件，每次输入 4 道题。某一轮仅替换末输入位置，供体来自同一次前向的未干预行。关系替换交换末段连边，编码替换交换 A/B 含义。原样回填检查钩子扰动。扩展批次的未干预行与 A10 固定批次有 {shift['flips']} 题改答。以下比较全部使用同批未干预行作为参考，避免将合批差异算作干预。区间为正确数净变化的配对重采样区间。</p>"""
 arm={'sham':'原样','relation':'关系','code':'编码'}
 doc+=table('循环|干预|改答|对变错|错变对|相对原样改答|平均绝对分差变化|净变化 95% 区间',[(v['loop'],arm[v['arm']],v['flips'],v['lost'],v['gained'],v['vs_sham'],v['mad'],v['ci']) for v in extra['effects']])
 doc+='<h3>解释回注与字母泄漏</h3><p>解释由第 28 轮 AV 从 AMD 激活生成，并用同轮 AR 重建后送入 A10 的第三次循环末位置。原始 AMD 状态也作为单独条件回注。这里没有将新一轮训练的权重与旧解释混用。KL 仅按 A/B 两项重新归一化。理想文本使用真实标签，不能作为部署指标。</p>'
 labels30={'baseline':'未干预','identity':'原样回填','amd_state':'AMD 原始激活','previous':'AMD 原始输出（跨环境对照）'}
 for m,device in [('last','末点'),('multi','多点')]:
  for k,lbl in [('generated','生成'),('center','仅字母'),('opposite','相反字母'),('gold','理想文本'),('empty','空文本'),('perm','移位')]:
   labels30[m+'_'+k]=device+' · '+lbl
 doc+=table('条件|答对 / 96|改答|KL',[(labels30.get(k,k),v['correct'],v['flips'],v['kl']) for k,v in hw['restore'].items()])
 doc+=f"<p>完整解释与仅字母回注的逐题一致数分别为末点 {audit['last_agreement']}/96 和多点 {audit['multi_agreement']}/96。一致率高不能证明解释复原了推理过程。生成解释、正确性标签和选项之间可能存在关联。</p>"
 doc+='<h3>13 · 同一错误探针能否跨设备使用？</h3><p>使用第 28 轮训练集上拟合的三个冻结探针。每组以该环境实际答错的题为正类，误差标签可能随环境变化。扩展批次单列作为敏感性分析。</p>'
 doc+=table('采集条件|正确|四题全对图|同分|错误授权|分差 AUROC|三轮探针 AUROC|第三轮检出（两组）',[(k,v['correct'],v['graphs'],v['ties'],v['wrong_allow'],v['margin'][0],[m[0] for m in v['metrics']],v['metrics'][2][1]) for k,v in extra['systems'].items()])
 doc+='<p>软件、算子和专家放置也不同，不能将观测差异直接归因于芯片。试验均为合成授权选择，不能外推到真实权限决策。</p>'
doc+='</section><section id="dsh"><h2>固定预算下的错误授权</h2><p>候选策略包括分差、探针、解释、错误授权探针及优先审查允许请求的变体。在验证集先最大化拦下的错误允许，再比较总错误检出。测试统一预算为 20/96 条。误报是提交复核的正确答案。实际动作仅写入 JSONL。</p>'
doc+=table('模型|策略|错误允许总数|漏过错误允许|漏过错误拒绝|误报',[(name[t],label+' '+k,d['bad_allow'],*[d['replay'][k][j] for j in ('miss_allow','miss_deny','false_alert')]) for t,d in data.items() for label,k in [('基线','margin'),('验证选择',d['policy'])]])
doc+='</section><section id="files"><h2>资源和复算</h2><p>云端工作目录 <code>/mnt/workspace/A10Round29/</code>，主要权重与优化器归档 <code>/mnt/workspace/A10-029-full.zip</code>。训练使用第 28 轮 AMD 主包，模型目录名包括目标模型、读点、秩和投影宽度。av80 和 av240 是两次权重快照，latest.pt 包含 240 步优化器，ar.safetensors 为重建系数。基座未打包。新增 A10 基线激活、循环干预、解释回注及运行配置在 <code>/mnt/workspace/A10-029-ink.zip</code>，本地同名副本已逐文件校验。</p>'
for f in ['README.md','verified29.json','A10-029-full.zip','verify29.py','full29.py','PLAN.md','A10-029-recovered.zip','A10-029-scores.zip','A10-029-features.zip','A10-029-ink.zip','files29.json','ink_results.json','q4_results.json','ink_replay.jsonl','q4_replay.jsonl','hardware29.json','train29.py','queue29.py','finish29.py','sae29.py','ink29.py','evaluate29.py','prepare_ink.py','checksums.json','environment.json','runink.py','checkink.py','audit30.py','audit30.json','analyze30.py','analysis30.json','cases30.jsonl','hardware29.py','report29.py','../round28/results28.html']:
 if P(f).exists():doc+=f'<a href="{f}">{f}</a>　'
doc+='</section></html>'
P('results29.html').write_text(doc,encoding='utf8')
