from pathlib import Path
p=Path('make28.py')
s=p.read_text(encoding='utf8')
i=s.index("doc+='</section>'",s.index(" doc+='<h3>换语言"))
s=s[:i]+""" if P('crosscheck26.json').exists():
  doc+='<h3>两组原题基线为什么不同？</h3><p>主实验与补测的原题文字、输入 token 数和批次顺序相同。两次运行重新加载模型，补测按包含中文在内的全部输入计算填充上限。下表比较这两次原题运行。不能仅凭这次差异断定填充是唯一原因。前表的改答数始终以同一补测内的原题为基线。</p>'
  doc+=table('模型|填充上限 主 / 补|改答|对变错|错变对|补测内重复最大分数差',[(labels[t],join([r['main_max'],r['extra_max']]),r['changed'],r['lost'],r['gained'],r['repeat_max']) for t,r in load('crosscheck26').items()])
"""+s[i:]
s=s.replace("'AMD-QUEUE.md',","'AMD-QUEUE.md','Extra28-q4.zip','Extra28-ink.zip','crosscheck26.py','crosscheck26.json','SHA256-28.txt',")
s=s.replace('python check_results.py q2 ink','python check_results.py q2 ink q4').replace('python verify28.py q2 ink','python verify28.py q2 ink q4').replace('Qwen4 主实验文件备齐后，可向前两条命令追加 q4。','运行 <code>python crosscheck26.py</code> 核对补测激活。').replace('</code> 、','</code>、')
s=s.replace('按 ink、q4、q2 隔离。','按 ink、q4、q2 隔离。每个主包内 new*.npz 保存原始激活 x、题号 ix 和候选分数 a。avlast.pt 与 avmulti.pt 含训练状态，*_avfree.safetensors 为投影与 LoRA，*_ar.safetensors 为重建系数，sae*.safetensors 为各读点字典。补测激活位于 Extra28 包，逐批回注分数和最终运行脚本位于 Replay28.zip。')
p.write_text(s,encoding='utf8')
