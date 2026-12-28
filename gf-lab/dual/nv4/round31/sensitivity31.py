from pathlib import Path as P
import numpy as np,json,zipfile,hashlib
r=P('../round30')
z=np.load(r/'probes.npz')
early,late=[z[f'{s}_out'][-256:,1] for s in [17,41]]
y=z['y'][-256:];wrong=y!=z['pred'][-256:]
risk=(2*y.astype('d')-1)*(early-.5)
opp=risk[np.arange(len(y))^1]
fall=(late>=.5)!=y
results=[]
for gap in [0,.01,.02,.025,.05,.075,.1]:
 lost=wrong&fall&(risk>gap)
 ids=(np.where(lost&(opp>gap))[0]+1792).tolist()
 results.append(dict(distance=gap,n=int(sum(lost)),strong_pairs=ids))
print(results)
P('sensitivity31.json').write_text(json.dumps(results,indent=2))
doc=P('offline31.html').read_text('utf8')
ex='<section><h2>两道题的读出有多稳定？</h2><p>1797 和 1925 题中，请求人均不在项目授权路径上，模型却选择了允许。第 17 层第一次执行时，标准答案 B 的线性分数分别为 0.524 和 0.548。以 0.5 为阈值，两题及各自的关系反转题均读对。下表要求一对题的两次读出都与阈值保持距离。分数没有经过概率校准。</p><table><tr><th>离阈值至少</th><th>原题保留数</th><th>配对也通过的原题</th></tr>'+''.join(f"<tr><td>{v['distance']}</td><td>{v['n']}</td><td>{v['strong_pairs'] or '无'}</td></tr>" for v in results)+'</table></section>'
doc=doc.split('</script>')[0]+'</script>'+ex+'</html>'
P('offline31.html').write_bytes(doc.encode())
