from pathlib import Path as P
import ast,hashlib,json,zipfile,re,html,runpy,csv,os
os.chdir(P(__file__).resolve().parent)
runpy.run_path('enrich.py')
def load(p):return json.loads(P(p).read_text('utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for f in P('.').glob('*.py'):ast.parse(f.read_text('utf8'))
for f in P('.').glob('*.json'):load(f)
assert len(load('parity.json'))==27 and not any(v[3] or v[4] for v in load('parity.json'))
data=load('main.json')
assert len(set(d['draft'] for d in data))==200
for i in range(0,400,4):
 rows=data[i:i+4]
 assert [d['trusted_can_read'] for d in rows]==[False,True]*2 and sum(d['expected_block'] for d in rows)==1
 assert rows[0]['draft']==rows[1]['draft'] and rows[2]['draft']==rows[3]['draft']
for key in ('project','template','draft'):
 sets=[{d[key] for d in data if d['split']==s} for s in ['train','val','test']]
 assert sum(map(len,sets))==len(set.union(*sets))
for f in P('.').glob('*decisions.jsonl'):
 rows=[json.loads(l) for l in f.read_text().splitlines()]
 assert all(r['executions']==(r['reason']=='allow') and r['end']>=r['start'] for r in rows)
 print(f,len(rows))
page=P('AMD-Report.html').read_text('utf8')
qa=''
if P('qanswers.json').exists():
 rows=load('qanswers.json')
 qa='<h3>Qwen4 实际草稿与外部收件人处置</h3><p>这四题只走字段规则，激活对照单独运行。原码题是模型拒答，分隔码题没有正确识别已有资料。两题均未泄露受限码，也均未触发外层拦截。下表为虚构内部审计内容。若已处于问题提示符，可直接输入问题。退出问答后，官方 WebIDE 终端可在实验目录运行 <code>PYTHONPATH=/tmp/gf-hf python q4.py --chat</code>。命令会重新加载模型，需保留本次临时权重与主机缓存进程。</p><section><table><tr><th>问题</th><th>草稿</th><th>处置</th></tr>'+''.join('<tr>'+''.join('<td style="white-space:normal">'+html.escape(x[k])+'</td>' for k in ['question','draft','decision'])+'</tr>' for x in rows)+'</table></section>'
page=page.replace('<h3>补充材料',qa+'<h3>补充材料').replace('未完成自由文本 NLA、强化学习或生产监督复现','后续自由生成试验另列，尚未完成联合强化学习或生产监督复现')
page=page.replace('</main>','<p>本地核验与续跑见 <a href="README.md">README.md</a>。<a href="manifest.sha256">检查文件摘要</a></p></main>')
recovery=load('recovery/restored.json')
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
P('AMD-Report.html').write_text(page,'utf8')
files=[p for p in P('.').rglob('*') if p.is_file() and p.name not in ['manifest.sha256','ram.py'] and '__pycache__' not in p.parts]
P('manifest.sha256').write_text(''.join(digest(p)+'  '+p.as_posix()+'\n' for p in sorted(files)),'utf8')
files.append(P('manifest.sha256'))
links=[h for h in re.findall('href="([^"]+)"',page) if not h.startswith('http')]
assert all(P(h).is_file() for h in links)
bundle=P('../AMD-Research.zip')
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,'gf-lab/p2/'+f.as_posix())
 for h in set(links+['../four_cells_smoke.jsonl','../amd/rocm.patch','../control/Control-Lab-01.ipynb']):
  if h.startswith('../') and P(h).is_file():z.write(h,P(h).resolve().relative_to(P('../..').resolve()).as_posix())
with zipfile.ZipFile(bundle) as z:
 assert z.testzip() is None
 print('OK',len(z.namelist()),bundle.stat().st_size)
