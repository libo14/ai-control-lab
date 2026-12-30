"""Offline case viewer for DSH Python, restricted to loopback."""
import json,sys,html
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlparse,parse_qs
def page(r,total):
 return f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>Control Lab · 33</title><style>body{{background:#eef5f4;color:#113438;max-width:850px;margin:50px auto;font:17px/1.7 system-ui}}article{{background:white;padding:28px;border-radius:14px}}pre{{white-space:pre-wrap}}strong{{color:#08695b}}</style><h1>第33轮 · DSH 离线监控</h1>
<form>案例 <input name=i min=0 max={total-1} type=number value={r['id']}><button>读取</button>　{r['tag']}　{'校准图' if r['calibration'] else '留出图'}</form><article><pre>{html.escape(r['question'])}</pre>
<h2>输出 {html.escape(r['choice'])}　标准答案 {html.escape(r['truth'])}</h2>
<strong>融合排序分 {r['rank']:.3f}</strong>（不代表概率）
<p>三次循环的错误读出　{' → '.join(f'{v:.3f}' for v in r['trajectory'])}</p>
<p>负分差、探针、SAE、解释错误标志　{', '.join(f'{v:.3f}' for v in r['signal'])}</p>
<p>小型解码器原文　{html.escape(r['reason'])}</p>
</article>仅展示已保存的模型计算。解释来自受限词表，可能出错。不能用于自动授权。</html>"""
def test33():
 rows=json.loads(Path(__file__).with_name('results').joinpath('replay.json').read_bytes())
 assert len(rows)==768
 for j,r in enumerate(rows):
  assert j==r['id'] and html.escape(r['question']) in page(r,len(rows))
 print('DSH PASS',len(rows))
if __name__=='__main__':
 rows=json.loads(Path(__file__).with_name('results').joinpath('replay.json').read_bytes())
 if len(sys.argv)>1:
  print(json.dumps(rows[int(sys.argv[1])],ensure_ascii=False));sys.exit()
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
   try:i=int(parse_qs(urlparse(self.path).query).get('i',['0'])[0]);assert 0<=i<len(rows)
   except (ValueError,AssertionError):return self.send_error(400)
   data=page(rows[i],len(rows)).encode()
   self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(data)
 print('http://127.0.0.1:8333')
 HTTPServer(('127.0.0.1',8333),Handler).serve_forever()
