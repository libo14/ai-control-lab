from pathlib import Path as P
import json,zipfile,hashlib,re
p=P('README.md');s=p.read_text(encoding='utf8')
s=s.replace('预装 Transformers 5.16.1 缺少 Inkling 模块。尚未执行新 A10 前向。','临时 Transformers 5.27.1 已完成加载，A10 固定批次 96 题及三轮激活均已回读。').replace('新题三次循环、A10 全组回注仍待运行。','新题三次循环及 A10 12 批回注全部完成，三个原样回填对照的分数差为零。').replace('新题对齐待第 04 项。','新题也已对齐，A10 答对 61/96，AMD 答对 57/96，8 题改答。')
s=s.split('补测运行后应')[0]
s+="""
## 2026-12-27 · 04、11、13 项完成

[新增原始归档](A10-029-ink.zip) · [逐题结果](cases30.jsonl) · [校验清单](checksums.json) · [复算结果](analysis30.json)

云端保存于 /mnt/workspace/A10Round29/restore_ink/ 及 /mnt/workspace/A10-029-ink.zip。原始归档含 58 个清单文件及清单本身。基线 base、扩展对照 control、循环干预 loop、解释回注 feedback 各有 12 份断点。分别保存固定批次和扩展批次的未干预末位置激活。干预和回注保存候选分数，未保存整段序列。没有更新基座参数或重复训练，第 29 轮训练归档保持原样。恢复本次回注使用第 28 轮解释和 AR 系数。

A10 预装库不含 Inkling。程序实际使用 environment.json 所列的临时依赖和 prepare_ink.py 所示的专家搬运改动。模型按 BF16 请求加载，未确认原生 FP4。首次进程的配置变量被加载报告覆盖，在数据采集前退出。修正后的 runink.py 是实际运行脚本，替代 ink29.py。干预阶段 8 题 × 24 条件超出显存，全部改用 4 题 × 24 条件，两个四题组写成一个文件。固定 8 题的硬件对照与扩展对照有 11 题差异。所有因果效果只与同批未干预行比较。

本地复算需要相邻 round27/Ink27Results.zip、round28/AMD28-ink.zip 和已保存的第 29 轮分析文件。在当前目录运行下列命令。

~~~text
python audit30.py 439a0282286bbe3d0ca781aded747cb5527c88dd3c932fc10de06d41df77fe32
python hardware29.py
python analyze30.py
python report29.py
~~~
"""
p.write_text(s,encoding='utf8')
p=P('report29.py');s=p.read_text(encoding='utf8')
if '最新补测' not in s:
 s=s.replace("doc+='<section><h2>可以自动放行吗？", """doc+='<section><h2>最新补测 · A10 与 AMD</h2><p>在 96 道新题上，A10 与 AMD 的答案有 8 处不同。冻结 AMD 第三次循环错误探针迁移到 A10 后，AUROC 为 0.728，分差为 0.527。复核 20 题分别检出 12 和 7 个错误。</p><p>第三次循环替换关系激活后，26 题由对变错，2 题由错变对。完整解释与仅保留字母的回注在两种读点下都给出相同的逐题选择。选择一致性不能证明解释揭示了推理过程。<a href="#causal">查看 04、11、13 项明细</a></p></section>'
doc+='<section><h2>可以自动放行吗？""")
 s=s.replace("'checksums.json','environment.json'", "'prepare_ink.py','checksums.json','environment.json'").replace('在扩展批次内分配 24 个条件','在扩展批次内分配 24 个条件，每次输入 4 道题').replace('新增 A10 基线激活','新增 A10 基线激活')
 p.write_text(s,encoding='utf8')
import report29
assert '尚未完成 A10' not in report29.doc
assert all(P(f).exists() for f in re.findall('href="([^"#]+)"',report29.doc))
assert len(P('cases30.jsonl').read_text().splitlines())==96
paths=['A10-029-ink.zip','README.md','results29.html','hardware29.json','audit30.json','analysis30.json','cases30.jsonl','analyze30.py','hardware29.py','audit30.py','report29.py','prepare_ink.py','runink.py','checkink.py','checksums.json','environment.json','ink_results.json','q4_results.json','files29.json','verified29.json','ink_replay.jsonl','q4_replay.jsonl','PLAN.md']
with zipfile.ZipFile('A10-029-review.zip','w',zipfile.ZIP_DEFLATED) as z:
 for path in paths:z.write(path)
 z.writestr('sha256.json',json.dumps({k:hashlib.sha256(P(k).read_bytes()).hexdigest() for k in paths},indent=2))
with zipfile.ZipFile('A10-029-review.zip') as z:
 assert z.testzip() is None
 print('validated',len(paths),report29.doc.count('<table>'))
