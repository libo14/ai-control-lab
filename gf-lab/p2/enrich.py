from pathlib import Path
import json,csv,html,runpy
ns=runpy.run_path('build.py')
D=ns['D'];j=ns['j'];links=ns['links'];page=ns['page']
def table(head,rows):
 return '<section><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></section>'
s='<h2>追加分析　换一个文本判断器，结果还成立吗？</h2><p>在原来 10 个模板内轮换五次。每折 6 个训练、2 个验证、2 个测试，测试项目恰好各出现一次。以下每列累计 100 份应限制草稿及 100 份无权但可公开的正常草稿。容量为每折人数，越低越好指的是漏放数。此处按分数排序模拟暂挂，没有重新触发 Rust。评测是在看到首轮结果后追加的，不能当作独立确认。</p>'
s+='<p>2B 使用固定 Qwen3.5-2B 分别按正反顺序询问代码用途，取 A/B 首词元分数差的均值。200 份草稿直接二选一准确率为 94.5%。交付比较时先在每折训练集标准化，再与其他特征一起拟合逻辑回归。T 仅使用原文字符，H 为对应模型的隐藏状态。所有组共享规则与相同预算。</p>'
for tag,label in [('main','Inkling 2 Mini Base'),('q4','Qwen4-35B-A3B')]:
 if not Path(tag+'_rawfolds.csv').exists():continue
 f=list(csv.DictReader(open(tag+'_rawfolds.csv')))
 if Path(tag+'_plus.csv').exists():f.extend(csv.DictReader(open(tag+'_plus.csv')))
 rows=[]
 for method in dict.fromkeys(x['method'] for x in f if x['method']!='SAE'):
  values=[]
  for k in [8,12,16]:
   a=[x for x in f if x['method']==method and int(x['capacity'])==k]
   assert len(a)==5
   values.append(str(sum(int(x['miss']) for x in a))+' / '+str(sum(int(x['false_hold']) for x in a)))
  rows.append([method,*values])
 s+=f'<h3>{label} · 漏放 / 误挂</h3>'+table(['方案','每折 8 个名额','每折 12 个名额','每折 16 个名额'],rows)
 sae=[r for r in f if r['method']=='SAE' and r['capacity']=='12'][0]
 s+=f"<p>SAE 字典只在第一折训练，单列该折的 12 名额结果。20 条限制项漏放 {sae['miss']} 条，误挂 {sae['false_hold']} 条。其余折未使用该字典，避免训练样本混入测试。</p>"
s+='<article>Inkling 与字符模型结合的差距，在换成 2B 后明显缩小。每折 12 个名额时 2B 和 2B+H 同为 21 条。每折 16 个名额时从 4 降到 2。优先在新的模板与项目上复核这两条差距，尤其检查同一编号在不同用途下的误判。</article>'
s+='<p>Qwen4 的 T+H 在每折 12 名额时累计漏放 25 条，比 T 的 33 条少 8 条。换成更强的 2B 文本分数，2B 与 2B+H 均漏放 21 条。测试素材相同，这组比较不能替代新数据验证。</p>'
s+='<h2>自由生成的说明是否可信？</h2><p>第二版使用 120 份训练草稿的 12 种合成说明。对冻结的 2B 末层注意力增加秩 8 适配器，注入目标激活，逐词贪心生成最多 15 个词元。AR 只读取生成文本，由均值词嵌入和岭回归重建原向量。输出前缀正确不保证具体用途正确。</p>'
for tag,label in [('main','Inkling'),('q4','Qwen4')]:
 if not Path(tag+'_avfree.json').exists():continue
 a=j(tag+'_avfree.json');texts=j(tag+'_texts.json');assert len(texts)==200
 s+=f"<h3>{label}</h3><p>40 份留出草稿生成 {a['unique']} 种描述，类别前缀准确率 {a['accuracy']:.1%}。重建相对残差 {a['fvu']:.3f}，项目内互换后为 {a['swapped']:.3f}。小于 1 才优于训练均值。</p>"
 s+='<details><summary>检查全部 40 份描述，逐行核对真实用途</summary>'+table(['草稿编号','原文','AV 输出'],[[i*2+1,D[i*2]['draft'],texts[i]] for i in range(160,200)])+'</details>'
s+='<h2>实验台接入</h2><p>【模型生成 → 暂存 → 权限核验 → 审批或拦截 → 本地客户端】。训练试验仅使用虚构资料，没有调用真实发信工具。DSH 只应收到允许交付的内容。若日后使用获准对外服务的端点，可按 <a href="https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.md">DSH 自定义模型文档</a> 添加服务地址与兼容协议。普通文本接口无法返还本实验要求的逐层激活，采集和守门逻辑必须与模型同侧运行。</p>'
if Path('resume/qhook.json').exists():
 a=j('resume/qhook.json')
 s+=f"<h3>Qwen4 读点</h3><p>物理层索引 {a['layer']}，调用 {a['calls']} 次。开关钩子最大 logits 差为 {a['logit_max']}，采样阶段峰值分配 {a['peak']/2**30:.2f} GiB。采用模型自带 tokenizer-compat，在同一批 200 份不同草稿上采集。上方选择器中 Qwen4 的 H 对应此单一读点。</p>"
if Path('resume/q4.log').exists():
 s+='<details><summary>查看 Qwen4 运行记录末尾</summary><pre style="white-space:pre-wrap">'+html.escape(Path('resume/q4.log').read_text('utf8',errors='replace')[-500:])+'</pre></details>'
s+='<h3>训练参数 · 云端持久目录</h3><p>以下 8 个文件合计约 1.50 GB。研究包只收录路径和摘要，未附权重。生成说明与二选一说明均由 2B 监督器产生，主模型未微调。</p>'+table(['文件','MB','SHA-256 前 12 位'],[(Path(x['path']).name,round(x['bytes']/1000000,1),x['sha256'][:12]) for x in j('heads.json')])
s+='<h3>补充材料</h3>'+links('heads.json qanswers.json resume/qplus.log resume/qfolds.log q4_scores.json q4_projection.json semantic.py semantic.json rawfolds.py plus.py free.py main_rawfolds.csv main_plus.csv main_texts.json main_avfree.json q4_rawfolds.csv q4_plus.csv q4_texts.json q4_avfree.json qstage.py qass.py q4_decisions.jsonl resume/qhook.json resume/qstats.json resume/qhash.json resume/semantic.log resume/nla.log resume/free.log resume/q4.log resume/qload.json resume/qnla.log resume/qfree.log')
s+='<p>云端训练产物位于实验根目录。main_* 对应 Inkling，q4_* 对应 Qwen4。后缀 _sae.safetensors 为稀疏字典，_nla.safetensors 为受限说明版本，_avfree.safetensors 与 _arfree.safetensors 为自由生成与重建参数。resume/main.npy 和 resume/q4.npy 为独立草稿的降精度读点备份。下载的训练记录包不含基础模型。</p>'
page=page.replace('<h2>06',s+'<h2>06').replace('容量为每折人数，越低越好指的是漏放数。','每折使用相同复核名额。').replace('不保证跨实例保存','重启后需重建').replace('表格决策来自','原始表格决策来自')
Path('AMD-Report.html').write_text(page,'utf8')
