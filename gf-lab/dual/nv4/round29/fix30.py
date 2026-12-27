from pathlib import Path as P
def corrected(s):
 return s.replace('m,info=Model.from_pretrained','m,loading=Model.from_pretrained').replace('print(info);usage()', "dump('load_report',dict(loading));print(loading);usage()").replace('any(info.get(k)','any(loading.get(k)')
s=corrected(P('runink.py').read_text(encoding='utf8'))
compile(s,'runink.py','exec')
P('runink.py').write_bytes(s.encode())
