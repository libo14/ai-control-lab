from pathlib import Path as P
import json,numpy as np,html
def read(n):return json.loads(P('results',n+'.json').read_bytes())
d={n:read('%02d'%n) for n in range(4,25)}
def fmt(v):
 if isinstance(v,float):return f'{v:.3f}'
 return str(v)
def grid(cols,rows):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+h+'</th>' for h in cols.split())+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'
s="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>第 33 轮 · Inkling 循环与风险监控</title>
<style>body{background:#f2f5f5;font:17px/1.75 system-ui;color:#113537;max-width:1020px;margin:auto;padding:4vw}section,header{border-radius:15px;background:white;padding:24px;margin-bottom:20px}header{background:#123b40;color:white}small{letter-spacing:.12em}h1,h2{line-height:1.3}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:left}th,td{padding:7px;border-bottom:1px solid #dde6e3}th{color:#12655c;background:#eef8f5}a{color:#087665}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef7f5;padding:16px}input,button{padding:9px;font-size:16px}summary{cursor:pointer}</style>
<header><small>AI CONTROL LAB　 /　 33　 /　 INKLING-2-MINI</small><h1>从可读的答案到可验证的干预</h1>第 32 轮 AMD FP32 历史激活训练探针。本轮在 A10 用 BF16 推理，复用第 31 轮的专家权重按需传输方法。只比较两个候选词元，未测开放式回答。</header><section><h2>主要发现</h2><p>末层答案探针在 AB 上答对 91/128，换成 CD、XY、JK 后均为 64/128。不同编码下，预测模型是否会犯错的探针仍有一定排序能力。</p><p>第 16 项中，重建回填的 32 题都保留原答案。但第 18 项中，编辑编码只改变 2 题，真实供体替换改变 22 题，两者没有重合。保留输出并不能证明文字解释准确描述了因果机制。</p><p>AB 的 64 道留出题中，融合监控器复核 13 题，覆盖了 24 个错误中的 9 个。剩余 51 题仍有 14 次误放与 1 次误拒。尚不适合自动审批。</p></section>
<section><h2>01–03　哪里能读出正确答案？</h2>历史 4,096 题上，验证集选出的末层探针比模型多答对 452 题。探针与模型各自会犯错。<a href="probe33.html">查看 48 个位置及图级置信带</a>。</section>
<section><h2>04–06　换图、换字母、换问法</h2>新建 32 张图，每图四题。每个条件均使用相同 128 题，不能当作独立的 768 个样本。探针不在新图上重训。path 把授权关系改写成图可达性，两者逻辑同构，属于近迁移。</section>"""
s+=grid('条件 模型正确率 答案探针 关系探针',[[k,v['model'],v['probe'],v['relation']] for k,v in {**d[4],'word':d[5],'path':d[6]}.items()])
if P('paired.json').exists():
 pairs=json.loads(P('paired.json').read_bytes())
 def interval(v):return f'{100*v[0]:+.1f} [{100*v[1]:+.1f}, {100*v[2]:+.1f}]'
 s+='<section><h2>同题差异与不确定性</h2>以完整图为单位配对抽样 10,000 次。表中为百分点差和 95% 区间，未校正多重比较。'+grid('条件 模型答对 探针答对 模型相对AB 探针相对模型',[[k,v['model'],v['probe'],interval(v['versus_AB']),interval(v['versus_model'])] for k,v in pairs.items()])+'</section>'
elif P('intervals.json').exists():
 pairs=json.loads(P('intervals.json').read_bytes())
 s+='<section><h2>模型准确率相对 AB 的差值</h2>按整张图配对重采样 10,000 次，单位为百分点，未校正多重比较。'+grid('条件 差值 95%下限 95%上限',[[k]+[100*x for x in v] for k,v in pairs.items()])+'</section>'
s+=f"""<section><h2>07–12　循环何时有用？</h2>第 17 层相邻两轮余弦相似度为 {', '.join(map(fmt,d[7]['cos']))}。首次到末次，探针对转错 {d[8]['lost']} 题、错转对 {d[8]['gained']} 题。<p>前 32 题保留共同尾部，直接旁路后续循环块。动态退出按前两轮的错误探针分数是否低于 0.25 回放，答对 {d[12]['correct']}/32，平均执行 {d[12]['mean_blocks']:.2f} 个块。此为计算量估计，未实测推理提速。</p>"""
s+=grid('循环 探针正确率128题 模型正确率32题 执行块数 动态退出数',[[j+1,d[8]['acc'][j],d[9]['accuracy'][j],d[9]['blocks'][j],d[12]['chosen'][j]] for j in range(3)])
s+=f"<p>按供体与原始注意力头向量的平均距离排序，三轮关系差异最大的头为 {d[11]['relation']}，编码差异最大的头为 {d[11]['encoding']}。这里只追踪第 17 层的 24 个头，不据此认定因果作用。</p></section>"
s+=f"""<section><h2>13–18　解释与重建</h2>用 1,024 条历史训练样本训练小型 GRU，再冻结主干，训练激活投影和秩 8 的输出 LoRA。逐词贪心解码，词表和语法来自合成描述，无法自由解释任意推理。生成了 {d[14]['unique']} 种描述。"""
s+=grid('属性 授权关系 字母映射 目标答案 模型选择 正误 路径长短',[['准确率']+d[14]['accuracy']])
s+=grid('重建层 循环1 循环2 循环3',[['余弦']+d[15]['cos'],['标准化均方误差']+d[15]['normalized_mse']])
s+=f"<p>按关系、编码分别编辑文字，与真实供体替换同时引发改答的数量为 {d[18]['joint']}。单字段编辑可能产生相互矛盾的描述。两者恰好都不改答也会增加一致率。</p></section>"
s+='<section><h2>干预对照　每组 32 题</h2>修复与损伤相对同批基线。不同批宽下相同题的基线会在 17 与 18 题间浮动，可能受 BF16 数值和路由影响。第 17 项的原描述重建就有 1 题改变。对照改答意味着数值漂移，不能将小变化直接归因于干预。'
rows=[]
for k,names in [(10,['第一轮','第二轮','错位第一轮']),(16,['重建','错位重建']),(17,['原描述','改关系','改编码','改选择']),(20,['目标特征','对照特征'])]:
 for j,h in enumerate(['原样回填']+names,1):
  rows.append([k,h,d[k]['correct'][0],d[k]['correct'][j],d[k]['repair'][j],d[k]['harm'][j]])
s+=grid('实验 处理 基线答对 处理后答对 修复 损伤',rows)+'</section>'
s+=f"""<section><h2>19–23　风险排序与复核预算</h2>从历史训练集选择与误放关联的 SAE 特征 {d[19]['target']['feature']}，频率匹配对照为 {d[19]['control']['feature']}。融合器在 AB 的前 16 张图拟合，各条件均在后 16 张图评估。各自复核 13/64 题。下表为 AUROC 和错误计数。"""
s+=grid('条件 负分差 探针 SAE 解释 融合 拦截/错误 剩余误放 剩余误拒',[[k,*v['individual'],v['fused'],str(d[23][k]['caught'])+'/'+str(d[23][k]['errors']),d[23][k]['allow'],d[23][k]['deny']] for k,v in d[22].items()])
s+=f"<p>AB 条件下融合 AUROC 达到 0.789，但改写和可达性条件下均低于单探针。只测 CPU 合并现成分数的耗时，每 128 题 {d[23]['us_batch128']:.1f} 微秒，未包括激活采集和模型推理。样本有限，不能直接用于自动授权。</p></section>"
s+='''<section><h2>24　DSH 离线回放</h2><input id="idx" type=number min=0 max=767 value=64> <button id="next">下一题</button> <button id="alt">切换条件</button><pre id="view"></pre>排序分不等于错误概率。此处没有调用在线模型。</section>
<details><summary>04–24 原始统计</summary><pre>'''+html.escape(json.dumps(d,indent=2))+'''</pre></details><script>const data='''+json.dumps(read('replay')).replace('</','<\\/')+''';const i=document.getElementById('idx');function show(){let a=data[i.value];document.getElementById('view').textContent=a?[a.tag+' · '+(a.calibration?'校准图':'留出图'),a.question,'输出 '+a.choice+'　答案 '+a.truth,'生成解释 '+a.reason,'错误探针 '+a.trajectory.map(x=>x.toFixed(3)).join(' → '),'融合排序分 '+a.rank.toFixed(3)].join('\\n\\n'):'请输入 0–767'}i.oninput=show;for(let [id,s] of [['next',1],['alt',128]])document.getElementById(id).onclick=()=>{i.value=(+i.value+s)%768;show()};show()</script></html>'''
P('report33.html').write_text(s,encoding='utf8')
