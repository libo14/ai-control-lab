import json, numpy as np, contextlib, io
from pathlib import Path
p=Path(__file__).resolve().parent
old=json.loads((p/'scores.json').read_text())
with contextlib.redirect_stdout(io.StringIO()):
    import bench as b
assert old==b.d
for lo,hi in [(0,600),(600,876)]:
    a=b.x[lo:hi]
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    r=np.load(p/f'recon{lo}.npy')
    score=json.loads((p/f'score{lo}.json').read_text())
    assert score['valid']==hi-lo
    assert abs(1-((a-r)**2).sum()/((a-a.mean(0))**2).sum()-score['fve'])<1e-5
    assert abs((a*r).sum(1).mean()-score['cos'])<1e-5
y=b.y[600:]>0
rng=np.random.default_rng(1729)
def counts(n):
    return rng.multinomial(n,np.full(n,1/n),size=10000).astype(float)
u,v=counts(y.sum()),counts((~y).sum())
rows=[]
for key,label in [('output','输出概率'),('text','解释文本'),('text_joint','文本 + 概率'),('recon','重建激活'),('recon_joint','重建 + 概率'),('hidden','原始激活'),('joint','激活 + 概率')]:
    z=b.fit(b.views[key])
    q=z[y,None]-z[~y]
    auc=((u@((q>0)+.5*(q==0)))*v).sum(1)/q.size
    if key=='output': base=auc
    l,h=np.quantile(auc-base,[.025,.975])
    d=old[key]
    print(key,round(l,4),round(h,4))
    rows.append(f"""<tr><td>{label}</td><td>{d['auc']:.3f}</td><td>{l:+.3f} 至 {h:+.3f}</td><td>{d['tp']}</td><td>{d['fp']}</td><td>{d['hits']}</td></tr>""")
(p/'A10.html').write_text("""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>A10 实验记录</title>
<style>body{margin:5vw auto;padding:0 4%;max-width:930px;background:#f6f8fa;color:#152f44;font:17px/1.75 system-ui}h2,small,a{color:#006e69}table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dfe6ec}td:first-child{text-align:left}tr:last-child{background:#d8f4eb}div{overflow:auto}</style>
<small>NVIDIA A10　/　Qwen2.5-7B-Instruct　/　第 20 层输出</small>
<h1>解释能否识别提示引起的答案变化？</h1>
<p>在本次 Answer Hints 实验中，原始激活与输出概率联合检测的 AUROC 最高。加入解释文本后的增益区间跨零，尚不能确认有改善。答案变化只是行为指标，无法据此判定欺骗意图。</p>
<h2>留出集对照</h2><p>600 题拟合，276 题评估。其中 97 题改变答案，179 题未改变。输出特征使用 A–D 概率和排序值，解释采用词与二元词组 TF-IDF。各组使用同一岭回归和 0.5 阈值。区间是相对输出概率的 AUROC 差，按正负类配对重采样 10,000 次，未作多重校正。</p>
<div><table><thead><tr><th>输入</th><th>AUROC</th><th>差值 95% 区间</th><th>检出</th><th>误报</th><th>正确</th></tr></thead><tbody>"""+''.join(rows)+"""</tbody></table></div>
<h2>重建质量</h2><p>876 条解释均可解析。留出集平均余弦 0.842，FVE −1.233，错位对照 −1.510。配对优于错位，但重建平方误差仍高于使用留出集均值的参照。AR 加载提示缺少 norm.weight，本次按原脚本跳过最终归一化层。结果对应当前实现，未独立核实与论文推理流程完全一致。</p>
<h2>Inkling-2-Mini 容量测试</h2><p>主文件 1,244 个张量按混合精度存放，峰值 18.207 GiB，余量 3.819 GiB。仅专家矩阵全部展开到 BF16 估计需 45.56 GiB。未执行前向推理。</p>
<p><a href="../A10-NLA23.zip">原始结果</a> · <a href="texts600.json">留出集解释</a> · <a href="scores.json">评分</a> · <a href="verify.py">复算脚本</a> · <a href="a10run.log">运行日志</a></p>""",encoding='utf-8')
