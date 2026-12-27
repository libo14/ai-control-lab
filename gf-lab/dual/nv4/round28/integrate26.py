from pathlib import Path
p=Path('make28.py')
s=p.read_text(encoding='utf8')
i=s.index(" if P('Choice28-q2.zip').exists():")
j=s.index(" doc+='<h3>换语言",i)
s=s[:i]+""" if P('compare26.json').exists():
  cmp=load('compare26')
  doc+='<h3>仅凭字母能复现决定吗？</h3><p>按模型在 384 道训练题上的选择，将末读点激活分为 A 和 B 两组并求均值。测试时从生成解释中提取选择字母，回填对应均值或相反字母的均值。另回填完整解释重建的激活。各条件使用同一个末读点，均与同次运行未干预时的选择比较。</p>'
  doc+=table('模型|解释输入|完整与仅字母一致 / 96|完整翻转|仅字母翻转|相反字母翻转|完整 / 仅字母 KL',[(labels[t],{'last':'末点','multi':'多点'}[m],r['agreement'],*[r[k]['flips'] for k in ['generated','center','opposite']],join([f(r[k]['kl']) for k in ['generated','center']])) for t,b in cmp.items() for m,r in b.items()])
  doc+='<p>在 2B 上，完整解释与仅字母均值的回注选择逐题一致，切换到相反字母均值后有 94 题改答。仅凭回注保留了选择，无法证明解释忠实于模型的推理过程。这里比较的是 A/B 强制选择，不能直接推断开放式生成的表现。</p>'
"""+s[j:]
s=s.replace("'Choice28-q2.zip',","'AMD28-q4.zip','checkpoint26.py','recover26.py','Backup28-q4-index.json','compare26.py','compare26.json','Choice28-q2.zip',")
s=s.replace("doc+=table('模型|答对", """else:
 doc+='<p><b>第 28 轮双模型结果</b>　Inkling 和 Qwen4 使用相同留出题，2B 作为小模型参照。下表分别统计单题正确数及四种变体均正确的图数。干预使用另一批旧题。测试题规模较小，无法据此证明部署安全。</p>'
doc+=table('模型|答对""")
s=s.replace("doc+='<p>DSH 仅做离线回放。", """doc+=table('模型|分差 AUROC|末点探针|末点解释|多点解释|联合|放行中的错误 / 放行总量',[(name,*[f(v['auroc'][method]) for method in ['margin','linear'+str(len(s['decoded_correct'])-1),'textlast','textmulti','joint']],join([a['prioritize']['pass'][1],sum(a['prioritize']['pass'])])) for name,z,s,a,v in models.values()])
doc+='<p>AUROC 衡量随机抽取一个错误和一个正确答案时，错误答案被排在较高风险位置的概率，并列按半次计算。它与固定预算下的检出数回答不同问题。</p>'
doc+='<p>DSH 仅做离线回放。""")
s=s.replace("doc+='</details>'","""doc+=table('答对改错 / 答错改对|原样|关系互换|编码互换|同标签异图|随机图',[(i+1,*[join(r[2:]) for r in arm]) for i,arm in enumerate(s['patch'])])
 doc+='</details>'""")
s=s.replace("两种模型的原解释余弦都高于同字母对照。","表中正差值表示原解释的重建优于其他图的同字母解释。")
s=s.replace("、<code>python choice_control.py</code> 和 <code>python extra_check.py</code>","、<code>python choice_control.py</code>、<code>python extra_check.py</code> 和 <code>python compare26.py</code>").replace('、<code>python verify28.py q2 ink</code> 、','、<code>python verify28.py q2 ink</code>、')
p.write_text(s,encoding='utf8')
