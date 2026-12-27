from pathlib import Path as P
p=P('AMD-QUEUE.md')
s=p.read_text(encoding='utf8')
start=s.index('## 2026-12-26')
end=s.index('## 启动与优先级')
s=s[:start]+"""## 2026-12-26 停机后核验

[实验报告](results28.html) · [本地归档清单](local_verified26.json) · [校验值](SHA256-28.txt)

- 主实验已完成。AMD28-q4.zip 包含 525 个清单文件，AMD28-ink.zip 包含 500 个。停机后再次核对了整包 SHA-256、逐文件摘要、四份训练检查点内部 CRC、新题索引与激活有限性。每个模型均有末点及多点的 LoRA、AR、优化器状态和 SAE。临时基座不在包中。
- Qwen4 的 384 条语言与顺序补测在 Extra28-q4.zip。原模型回注 12 批在关机前已完成，原样回填翻转 0 题，末点与多点生成回注各翻转 30、10 题。仅有云端日志读数，逐题原件待取回。Inkling 补测最后确认 9/48 批，当时尚未开始回注，之后状态未知。
- 下次先检查 /mnt/workspace/AMD28/ 的 resume26.log、check26.log、extra_ink/out.json、restore_ink/restore.json 和 restore_q4/restore.json。检查 /mnt/workspace/ 的 Replay28.zip、Extra28-ink.zip 和 Backup28-q4-index.json。如果齐全，取回并复算即可，无需下载基座。
- 如缺失，先读回已有的 cross*.npz 和 feedback*.npz，核对 spec.json 与源码摘要。只补缺失的模型和阶段。实际回注脚本备份为 inject28_final26.py，部署名为 inject28.py。它在主包打包后补入无选项时回填原样的处理。Qwen4 权重只在需补跑该模型时恢复。不要清除已完成的目录。
- DSH 仅做离线回放。主实验和 2B 对照可在本地重算。最终补测包未取回前，extra_check.py 和 compare26.py 只能复算 2B 回注。下载的主包保持原样。

"""+s[end:]
p.write_text(s,encoding='utf8')
p=P('make28.py')
s=p.read_text(encoding='utf8').replace("'AMD-QUEUE.md',","'AMD-QUEUE.md','local_verified26.json','safeguard26.py','inject28_final26.py',")
s=s.replace('补测激活位于 Extra28 包，逐批回注分数和最终运行脚本位于 Replay28.zip。','Qwen4 补测激活在 Extra28-q4.zip。Replay28.zip 为云端计划生成的回注归档，是否生成待查。')
i=s.index("doc+=table('模型|答对")
s=s[:i]+"""if not P('Replay28.zip').exists():
 doc+='<p><b>停机后已核验</b>　两款模型的主实验、激活、AV/AR、SAE 和训练状态均有本地完整包。Qwen4 的 384 条补测也已下载。Qwen4 回注已在云端跑完，日志中原样、末点生成、多点生成各翻转 0、30、10 题。逐题文件尚未取回。Inkling 补测最后确认 9/48 批，后续进度待查。下方回注表只展示已在本地复算的模型。<a href="AMD-QUEUE.md">查看恢复步骤</a>。</p>'
"""+s[i:]
i=s.index(" if P('crosscheck26.json').exists():")
s=s[:i]+""" if 'q4' not in extra and P('Extra28-q4.zip').exists():
  with zipfile.ZipFile('Extra28-q4.zip') as qzip:
   qc=get(qzip,'extra_q4/out')
   qa=np.load(io.BytesIO(qzip.read('extra_q4/score.npz')))
   for n,key in enumerate(['original','repeat','reorder','zh']):
    yp=qa['a'][n].argmax(1)
    assert (yp==qa['y']).sum()==qc[key]['correct'] and (yp!=qa['a'][0].argmax(1)).sum()==qc[key]['changed']
   doc+=table('模型|原题|重复|边顺序反转|中文',[(labels['q4'],*[join([v['correct'],v['changed']]) for v in qc.values()])])
"""+s[i:]
p.write_text(s,encoding='utf8')
