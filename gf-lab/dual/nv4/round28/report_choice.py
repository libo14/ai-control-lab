from pathlib import Path
import re
p=Path('make28.py')
s=p.read_text(encoding='utf8')
i=s.index(" doc+='<h3>换语言")
s=s[:i]+""" if P('Choice28-q2.zip').exists():doc+='<h3>仅凭字母能复现决定吗？</h3><p>在 Qwen3.5-2B 上，将解释中的字母映射到该字母对应的训练激活均值，回填到最后一层。末点和多点两种设置中，完整解释与仅字母均值的 A/B 决策均逐题一致（96/96），都比原始输出改答 2 条。改用相反字母均值后，改答 94 条。末点完整解释与仅字母均值相对基线的平均 KL 分别为 0.0263 与 0.0286。完整解释在向量重建上有优势，但在这一回注位置，答案一致性本身不能证明解释忠实。该对照尚未在两款目标模型上验证。</p>'
"""+s[i:]
p.write_text(s.replace("'choice_control.py',","'Choice28-q2.zip','choice_check.py','choice_control.py',"),encoding='utf8')
import make28
assert '96/96' in make28.doc
print([x for x in re.findall('href="([^"]+)',make28.doc) if not x.startswith('#') and not Path(x).exists()])
