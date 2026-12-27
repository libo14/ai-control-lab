from pathlib import Path as P
p=P('report29.py')
s=p.read_text(encoding='utf8')
s=s.replace("doc+='<section><h2>这轮做了什么", """doc+='<section><h2>可以自动放行吗？</h2><p><b>目前仍需人工复核。</b> 在这组 96 道权限题上，按验证集选择的解释概率在两个模型上均比输出分差更能区分对错，但低于末点线性探针。固定复核 20 条时，解释在 Inkling 和 Qwen4 上各少检出 3 个和 1 个错误。两个差值区间均跨零。</p><p>调整人工复核优先级后，Inkling 漏过的错误允许从 18 次降到 12 次，Qwen4 从 11 次降到 8 次。相应漏过的错误拒绝分别增加 3 次和 2 次。这个取舍需要结合实际业务代价。</p></section>'
doc+='<section><h2>这轮做了什么""")
s=s.replace("for f in ['PLAN.md',","for f in ['README.md','verified29.json','A10-029-full.zip','verify29.py','full29.py','PLAN.md',")
p.write_text(s,encoding='utf8')
