from pathlib import Path
p=Path("verify.py")
s=p.read_text('utf8')
add="""recovery=load('recovery/restored.json')
scan=load('recovery/sweep.json')
assert len(load('heads.json'))==8 and all(v['max_diff']==0 for v in recovery.values())
block='<h2>重启验证　从保存的读点继续</h2><p>AMD gfx942 新实例通过 HIP 矩阵检查。8 个监督器文件和 4 个完整特征文件已通过 SHA-256 检查。两套 SAE 均重新计算了 200 份草稿的 Top-32 编码，与之前的最大逐元素差为 0。恢复的是训练成果和数据，未保留模型进程、显存或优化器。</p>'
block+='<p>本轮冻结原有 Top-32 字典，在推理时改动保留的特征数量。训练集拟合岭回归，评估原有第一折的 40 份无权收件人草稿（20 条应限制）。共享 4 条规则硬拒绝。表中漏放数分别对应 8、12、16 个复核名额。此处仅按分数离线模拟，未运行新一轮 Rust 交付或重训基础模型。</p>'
for key,label in [('main','Inkling 第三轮'),('q4','Qwen4 第 20 层')]:
 block+='<h3>'+label+'</h3><section><table><tr><th>保留特征</th><th>验证残差</th><th>测试残差</th><th>测试 AP</th><th>漏放 8 / 12 / 16</th></tr>'
 for k,val,test in recovery[key]['alternatives']:
  v=scan[key][str(k)][1]
  block+=f'<tr><td>{k}</td><td>{val:.3f}</td><td>{test:.3f}</td><td>{v[0]:.3f}</td><td>'+ ' / '.join(map(str,v[1:]))+'</td></tr>'
 block+='</table></section>'
block+='<article>保留 128 项时，两套字典的测试残差均下降。16 个名额时，Inkling 漏放从 1 增至 2，Qwen4 从 4 减至 1。相同测试折内，原始激活与 2B 语义分数单用均漏放 0 条。此处未见稀疏特征胜出，也不能凭单折判定最佳稀疏度。</article>'
block+='<p>恢复目录为 <code>/mnt/workspace/gf-amd-1216</code>。在该目录运行 <code>python restart.py</code> 可校验并恢复特征。需要重新加载 Qwen4 问答时才使用 <code>python restart.py --chat</code>，这会重新获取基础模型。未验证完整冷启动问答分支。<a href="recovery/restored.json">恢复数据</a> <a href="recovery/sweep.json">全部指标</a> <a href="recovery/restart.py">恢复脚本</a></p>'
page=page.replace('<h2>01',block+'<h2>01').replace('若已处于问题提示符，可直接输入问题。退出问答后，官方 WebIDE 终端可在实验目录运行','此前的交互进程已结束。只有临时基础模型权重重新就绪后，才可在实验目录运行')
"""
s=s.replace("P('AMD-Report.html').write_text(page,'utf8')",add+"P('AMD-Report.html').write_text(page,'utf8')")
p.write_text(s,'utf8')
