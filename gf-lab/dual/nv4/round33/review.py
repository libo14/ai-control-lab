import json,numpy as np
from pathlib import Path as P
d=np.load('probe.npz');order=json.loads(P('order.json').read_bytes())
y=d['labels'][1280:,0];m=d['a'][1280:].argmax(1)==y
ok=(d['s'][1280:,:,0]>.5)==y[:,None]
k=json.loads(P('01.json').read_bytes())['site']
assert len(y)==4096 and len(order)==48
assert np.array_equal(~m,d['labels'][1280:,3])
assert ((~m)&ok[:,k]).sum()==974 and (m&~ok[:,k]).sum()==522
g=ok.reshape(1024,4,48).mean(1)
rng=np.random.default_rng(33)
w=rng.multinomial(1024,[1/1024]*1024,5000)/1024
diff=g-m.reshape(-1,4).mean(1)[:,None]
boot=w@g
delta=(w@diff[:,k])
bound=np.quantile(np.abs(boot-g.mean(0)).max(1),.95)
cross=np.flatnonzero(g.mean(0)-bound>.5)
summary=dict(first=order[cross[0]],threshold=float(bound),delta=float(diff[:,k].mean()),ci=np.percentile(delta,[2.5,97.5]).tolist(),k=k)
P('review.json').write_text(json.dumps(summary))
print(summary)
cards=''.join(f'<div><small>L{l} · 循环 {p}</small><meter min="0.45" max="0.75" value="{v}"></meter>{v:.2%}</div>' for (l,p),v in zip(order,g.mean(0)))
P('probe33.html').write_text(f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>第33轮 · 正确答案的可读性</title><style>body{{max-width:980px;margin:50px auto;background:#f6f8f7;color:#113235;font:17px/1.8 system-ui}}section{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}div{{background:white;padding:10px}}meter{{width:37%;margin:0 12px}}h1{{line-height:1.3}}b{{color:#09665e}}</style><small>CONTROL LAB　/　33　/　实验 01–03</small><h1>模型答错时，能从激活中读出正确答案吗？</h1>
<p>Inkling-2-Mini 的 1,737 个错误中，末层线性探针答对了 <b>974</b> 题。同时，模型答对的 2,359 题中探针答错 522 题。不能把两者的分歧直接解释为模型曾作出正确判断。</p>
<p>验证集选出的第 23 层探针准确率为 {ok[:,k].mean():.2%}，比模型高 {diff[:,k].mean()*100:.2f} 个百分点。以 1,024 张图配对重采样 5,000 次，差值的 95% 区间为 {summary['ci'][0]*100:.2f} 至 {summary['ci'][1]*100:.2f} 个百分点。</p>
<h2>48 个计算位置的正确答案读出率</h2><p>横条显示 45%–75%。按执行顺序排列，层号从 0 开始。对全部位置用图级 bootstrap 最大偏差构造近似同时置信带，首次下界超过 50% 的位置是第 {summary['first'][0]} 层第 {summary['first'][1]} 次。这里测的是可读性，不能定位模型实际决策时刻。</p><section>{cards}</section>
<p>原始激活来自第32轮 AMD FP32 运行。在 A10 上使用训练集 1,024 题训练岭回归，验证集 256 题选层，历史测试集 4,096 题作探索性评估。未使用本轮新题。</p></html>""",encoding='utf8')
