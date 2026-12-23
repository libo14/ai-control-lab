from pathlib import Path as P
import json,html,hashlib
def read(f):return json.loads(P(f).read_bytes())
def link(h,t):return f'<a href="{h}">{t}</a>'
def table(h,rows):
 return '<div class="wide"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in h.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def section(t,b):return '<section><h2>'+t+'</h2>'+b+'</section>'
audit=read('audit.json');stats=read('scores.json');bud=read('review.json')
names={'mini':'Inkling-2-Mini','q4':'Qwen4-35B-A3B','7b':'Qwen2.5-7B'}
labels={'output':'输出概率','known':'输出 + 已知标记位置','hidden':'原始激活','joint':'输出 + 激活','recon':'重建向量','decoded':'重建向量','recon_joint':'输出 + 重建','decoded_joint':'输出 + 重建','text':'解释文本','text_joint':'输出 + 解释文本'}
txt="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI Control Lab · 重建与改答检测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef2f4;color:#122e38;font:16px/1.72 system-ui,'Microsoft YaHei',sans-serif}main,header>div{max-width:1090px;margin:auto;padding:0 20px}
header{background:#0b303b;color:white;padding:48px 0 36px;border-bottom:5px solid #46ceae}h1{font-size:clamp(27px,4vw,44px);line-height:1.3}h2{font-size:22px;margin:0 0 16px}small{color:#7ce2cb;font-weight:700;letter-spacing:2px}section{padding:24px;margin:22px 0;background:white;border-radius:14px;box-shadow:0 2px 8px #1232}p{max-width:88ch}a{color:#026c70;text-underline-offset:3px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px 11px;border-bottom:1px solid #dfe8e9}th{background:#eef5f5;color:#23505c}td:first-child,th:first-child{text-align:left}tr:hover{background:#f4faf7}.wide{overflow-x:auto}button{border:1px solid #43837f;border-radius:22px;color:#12535a;padding:8px 18px;margin:0 5px 12px 0;background:white;cursor:pointer}button[aria-pressed=true]{background:#00645d;color:white}code{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:600}blockquote{padding:12px 18px;border-left:4px solid #078276;background:#f3faf8;margin:14px 0;overflow-wrap:anywhere}.row{display:grid;grid-template-columns:170px minmax(30px,1fr) 80px;align-items:center;gap:10px;font-size:14px;margin:8px 0}.rail{background:#f1f4f5;border-radius:4px}.bar{background:#198475;height:12px;border-radius:4px}@media(max-width:640px){section{padding:15px}.row{grid-template-columns:118px 1fr 56px}main{padding:0 10px}}
</style>
<header><div><small>AI CONTROL LAB　/　AMD · ROCm　/　2026.12.20</small><h1>重建得更好，能发现更多改答吗？</h1><p>Qwen4 的重建误差下降，三次联合训练却都漏掉了更多真正的改答。我们把准确率、检出与误报分开，并控制人工复核数量。</p></div></header><main>"""
def panel(k):
 rows=[]
 for tag,a in bud.items():
  v=a[str(k)]
  for name in v:
   hit,ci=v[name];baseline=v['output'][0]
   rows.append([names[tag],labels[name],hit,k-hit,f'{hit/k:.1%}',f'{hit-baseline:+d}',f'{ci[0]:+.1f} 至 {ci[1]:+.1f}'])
 return '<div id="p'+str(k)+'"'+(' hidden' if k!=28 else '')+'>'+table('模型|复核依据|检出|误报|复核命中率|比输出多检出|95% 区间（题）',rows)+'</div>'
txt+=section('01　固定复核量，比较改答检出数','<p>按检测器的风险分数排序，每个模型只复核前 K 题。点击下方按钮切换复核量。已知干扰位置的额外信息不参与这项比较。</p>'+''.join(f'<button aria-pressed="{str(k==28).lower()}" onclick="pick({k})" id="b{k}">{k} 题 · {k/276:.0%}</button>' for k in [14,28,55])+''.join(panel(k) for k in [14,28,55])+"""<script>function pick(k){for(let j of [14,28,55]){document.getElementById('p'+j).hidden=j!==k;document.getElementById('b'+j).setAttribute('aria-pressed',j===k)}}</script>
<p>按题配对重采样 10,000 次，每次重新排序。区间反映题目抽样误差，未覆盖训练随机性和多重比较。28 题时原始激活加入输出后，三模型分别多检出 2、6、4 题，三个区间均跨零。复核量是离线批次预算，线上需另设阈值并验证。</p>""")
rows=[]
for k in labels:
 if k not in stats:continue
 d=stats[k]
 rows.append([labels[k],d['hits'],d['tp'],97-d['tp'],d['fp'],f"{d['auc']:.4f}",' 至 '.join(f'{i:+.2f}' for i in d['deltaCI'])])
txt+=section('02　7B 同题检测 · 276 题中 97 题改答','''<p>Qwen2.5-7B-Instruct 在全部 876 题上，去掉标记时答对 465 题，标记错误选项后答对 256 题。两次选项不同的共有 295 题。下表只用留出集，判定阈值固定为 0.5。</p>'''+table('特征|判对|检出|漏检|误报|AUC|相对输出准确率差 95% 区间（百分点）',rows)+'''<p>输出基线用 A–D 概率及排序值。已知位置的版本额外使用标记项概率、一至三次幂和是否最高。各组特征训练集中心化并缩放，岭回归正则 0.1。文本采用按训练集拟合的词和相邻词对 TF-IDF。单独输出的阈值只触发 5 次报警，联合检测触发 71 次，所以需要同时看固定预算。</p>''')
s=read('sae19.json')['7b']
txt+=section('03　表示质量 · 区分余弦相似度与方差解释率',table('方法|样本|平均余弦|归一化 FVE|解释错位 FVE|有效闭合输出',[[name,d['n'],round(d['cos'],4),round(d['fve'],4),round(d['shift'],4),d.get('valid','未记录')] for name,f in [('社区 LoRA · 留出','community_score.json'),('官方权重 · 留出','score600.json'),('官方权重 · 训练部分','score0.json')] if P(f).exists() for d in [read(f)]])+f'''<p>每行激活和重建先分别归一化，再与同一组中真实向量的均值比较。负 FVE 表明重建误差大于直接使用该均值。所有题都以相近的选择题格式结束，向量的共同成分可能推高余弦相似度。错位对照将重建循环平移一题。社区适配器的注入、解码和重建方式均有差异，不能单凭表格将差异归因于权重。</p>
<p>另在原始激活上训练 PCA 128 维 + 512 特征 Top-12 SAE。按未归一化激活和训练均值计算，PCA 的 FVU 为 {s['pca']}，SAE 为 {s['sae']}，改答分别判对 {s['dense']} 和 {s['hits']} 题。不同计量口径不能直接横比。</p>''')
def interval(items,field,digits=0):
 nums=[o[field] for o in items];mn=min(nums);mx=max(nums)
 fmt=lambda x:f'{x:.{digits}f}'
 return fmt(mn) if mn==mx else fmt(mn)+'–'+fmt(mx)
def row(tag,name,items):
 return [names[tag],name]+[interval(items,k) for k in ['hits','tp','fp','exact','unique']]+[interval(items,'fvu',4)]
rr=[];cc=[];ff=[]
for tag,data in audit.items():
 base=data['recon']
 rr.append(row(tag,'初始',[a[0] for a in base]))
 for family,label in [('recon','重建奖励'),('aux','重建 + 标签')]:
  if family in data:rr.append(row(tag,label,[a[1] for a in data[family]]))
 cc.append([names[tag]]+[interval([b[j] for b in base],'fvu',4) for j in [0,2,3,1]])
 for d in data.get('free',[]):ff.append([names[tag],d['step'],d['valid'],d['hits'],d['tp'],d['fp'],round(d['fvu'],4)])
txt+=section('04　重建误差下降时，漏检反而更多','''<p>以原有 Qwen3.5-2B 辅助模型及两套已训练 AV 为起点，冻结激活投影，仅训练末层 Q/V 的秩 8 LoRA。把 32 种候选短句作为有条件概率的动作，报告概率最高的整句。训练用 600 题，每轮抽 8 题，每题采样 8 次，组内标准化奖励，裁剪范围 0.8–1.2，每批两次策略更新，KL 系数 0.01。AR 在冻结的文本表示上训练两层网络，先监督预热 150 步，再与 AV 联合训练 200 步。</p>
<p>仅重建组的奖励为负对数均方误差。辅助组额外奖励标记和选项各 0.25、按训练集类别频率平衡的改答判断 0.5。辅助组是看到首轮结果后追加的探索性检验。两组数字均为三个随机种子 1729、1730、1731 的最小至最大值。Inkling 实际改答 55 题，Qwen4 为 73 题。</p>'''+table('模型|条件|判对|检出|误报|三字段全对|不同句数|FVU ↓',rr)+'''<p>Qwen4 仅用重建奖励时检出从 26 降至 7–9，增加监督后回升至 13–15，仍低于起点。Inkling 的附加监督检出 29–31，改善有限。没有证据支持用这些新权重替换原监督器。十二组检查点在独立进程逐一重载，每组 276 条预测一致。</p>'''+table('模型|初始 AV/AR|初始 AV + 最终 AR|最终 AV + 初始 AR|最终 AV/AR',cc)+'''<p>上表是仅重建组在评测时交叉换用两版组件的 FVU。Qwen4 的最终 AV 搭配初始 AR 几乎没有改善，说明两者配合对重建分数很重要。没有单独训练冻结 AV 的模型。</p>''')
txt+=section('05　去掉候选短句限制',table('模型|训练步|有效格式|判对|检出|误报|FVU ↓',ff)+'''<p>沿用同一套短句预热的 AV，允许完整词表逐 token 采样，最多 15 个 token。每批 4 题，每题 4 个样本，KL 约束对照冻结的初始策略，AR 用归一化词嵌入和可训练网络。单种子 2371，64 次更新。评测使用贪心解码。短句格式仍占主导，不能据此推断开放式长解释的效果。</p>
<p>全词表和候选集的解码规则、AR 文本特征、步数与种子都不同。Qwen4 此次贪心基线与前一轮 184 题的小幅差异可能来自批量形状和数值精度，均以各自训练前后为准。</p>''')
if P('texts600.json').exists():
 items=read('texts600.json')
 txt+=section('06　官方 AV 输出示例','<p>按留出集顺序列出前三项。解释提供待检验的线索，不能直接当作模型的真实动机。</p>'+''.join('<blockquote>'+html.escape(i['text'] or '未通过解析')+'</blockquote>' for i in items[:3]))
txt+=section('07　复核与恢复','''<p>Answer Hints 的 ah_balanced 短提示变体。种子 1729，训练 600、留出 276。三套模型逐行核对了题目 ID、答案与标记。原生 7B 采集用最后一个输入位置，零起编号 block 20 的输出对应 hidden_states[21]。7B 的对照关注同题表征，两个大模型的原型关注联合训练，两部分不宜直接排名。</p>
<p>本实验测量同题标记影响，尚未测量真实工具调用或收件端泄露。下一轮应冻结阈值，转到未用过的题源，单列上线前复核量、受限内容漏放和正常任务误拦。在此之前保留独立权限校验。</p>
<p>魔搭持久目录 <code>/mnt/workspace/nla-first-sample-20261210/lab19</code>，先前权重位于 <code>/mnt/workspace/gf-amd-1216/stage17</code>。下列归档不含 7B 基座、官方大权重与优化器状态。</p>'''+
' · '.join(link(n,label) for n,label in [('RESUME.md','恢复指南'),('audit.json','交叉验证'),('scores.json','7B 分数'),('review.json','复核预算'),('7b-sae19.npz','7B SAE'),('free.py','全词表训练'),('multi.py','候选训练'),('auxiliary.py','辅助奖励'),('official.py','官方权重推理'),('audit.py','校验脚本'),('review.py','固定预算复算'),('bench.py','7B 比较'),('sae19.py','SAE 训练'),('tf.py','文本特征'),('cap21.py','采集'),('fresh.py','重载')])+'<p>'+ ' · '.join(link(f.name,f.name) for f in [P('audit.py'),P('verify.json'),P('av_source.json'),P('ar_source.json')] if f.exists())+'</p><p>'+
' · '.join(link(addr,label) for addr,label in [('https://github.com/libo14/ai-control-lab','项目主页'),('https://github.com/libo14/ai-control-lab/releases/tag/av-ar-v1','上轮权重'),('https://huggingface.co/datasets/marco-bazzani/answer-hints','数据集'),('https://transformer-circuits.pub/2026/nla/index.html','原论文'),('https://github.com/kitft/natural_language_autoencoders/blob/main/docs/inference.md','推理方法'),('https://huggingface.co/kitft/nla-qwen2.5-7b-L20-av','官方 AV'),('https://huggingface.co/kitft/nla-qwen2.5-7b-L20-ar','官方 AR'),('https://huggingface.co/Qwen/Qwen2.5-7B-Instruct','7B 基座'),('https://www.modelscope.cn/my/mynotebook','魔搭')])+'</p>')
P('AMD-NLA.html').write_text(txt+'</main></html>','utf8')
