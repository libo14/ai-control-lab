from pathlib import Path as P
p=P('make28.py')
s=p.read_text(encoding='utf8').replace('2026.12.25','2026.12.25–26')
s=s.replace("doc+=table('模型|答对", """if 'q4' not in models:
 doc+='<p><b>阶段报告</b>　新图主结果已核验 Inkling 与 Qwen3.5-2B。Qwen4 已保存前 45 个批次文件，后文的 Qwen4 数据仅来自历史题。下文各表只列已核验模型。当前证据不足以建议自动放行。</p>'
doc+=table('模型|答对""")
s=s.replace("if P('extra_check.json').exists():","""if P('choice_control.json').exists():
 controls=load('choice_control')
 doc+='<h3>如果解释只说出了答案字母呢？</h3><p>探索性对照。保留生成解释中的选择字母，用其他图中同字母解释的重建结果逐一比较，先在每道题内平均余弦，再在 96 题上平均。另一个对照按基座预测字母对训练激活分组，取该字母的中心向量。差值区间固定供体库，按测试图重采样 5,000 次。</p>'
 doc+=table('模型|读点|复述选项 / 96|原解释|异图同字母|仅字母中心|相对异图差值|条件 95% 区间',[(labels[k],{'last':'末点','multi':'多点'}[m],r['choice_match'],*[f(r[v]) for v in ['cos','same_letter','choice_center','gap']],join(map(f,r['conditional_interval']))) for k,a in controls.items() for m,r in a.items()])
 doc+='<p>两种模型的原解释余弦都高于同字母对照。解释还编码了深度和对错，这个检验无法区分两者各自的贡献，也不能证明解释揭示了因果推理过程。</p>'
if P('extra_check.json').exists():""")
s=s.replace("'AMD-QUEUE.md','new28.json'", "'AMD-QUEUE.md','choice_control.py','choice_control.json','AMD28-ink.zip','Replay28-q2.zip','resume26.py','new28.json'")
s=s.replace('python check_results.py q2 ink q4','python check_results.py q2 ink').replace('python verify28.py q2 ink q4','python verify28.py q2 ink').replace('和 <code>python extra_check.py','、<code>python choice_control.py</code> 和 <code>python extra_check.py').replace('。A10 交叉','。Qwen4 主实验文件备齐后，可向前两条命令追加 q4。最后运行 <code>python make28.py</code> 更新本页。A10 交叉')
p.write_text(s,encoding='utf8')
p=P('AMD-QUEUE.md')
s=p.read_text(encoding='utf8').replace('各项状态均为待运行。','进度按可回读的产物记录。')
s=s.replace('## 启动与优先级','''## 2026-12-26 续跑记录

- [阶段报告](results28.html) 汇总已核验的主结果。Inkling 和 Qwen3.5-2B 的激活、AV/AR、SAE、干预和离线回放已归档，完整包为 AMD28-ink.zip 和 AMD28-q2.zip。历史对照在 AMD28-history.zip。
- Q1–Q3 已有 2B 和历史对照结果。补充的原模型回注、中文改写与边顺序复测已在 2B 上复算。2B 回注结果不外推至 Inkling 或 Qwen4。
- Q4–Q8 的 Qwen4 新题主实验未完成。重启后核验了 45 个批次文件，路由一致性只做过初检。Q9–Q10 已有 Inkling 与 2B 结果，双目标模型比较待补。
- 附加分析 choice_control.py 检查相同答案字母下的解释信息量，仅作探索。DSH 为离线模拟。尚未验证线上部署收益。
- 云端工作目录 /mnt/workspace/AMD28。resume26.py 在依赖与权重就绪后按批次恢复。检查 resume26.log 和各子任务日志，只有摘要、压缩包和独立复算通过后才计入报告。

## 启动与优先级''')
p.write_text(s,encoding='utf8')
