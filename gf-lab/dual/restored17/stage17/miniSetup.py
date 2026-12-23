from pathlib import Path as P
p=P('stage17')
def change(old,new,edits):
 s=P(old).read_text()
 for a,b in edits:s=s.replace(a,b)
 compile(s,new,'exec');(p/new).write_text(s)
change('stage17/paired17.py','mini17.py',[("tag=='main'","tag=='mini'"),("('main','q4')","('mini','q4')"),('exec(source)',"exec(source.replace('/tmp/ink','/tmp/ink2').replace('stage17/load.json','stage17/miniload.json'))")])
change('../reload.py','minireload.py',[("root='dual21/'+tag","root='dual21/main'")])
change('stage17/eval17.py','minieval.py',[("'resume/'+s+'_full.npy'","'resume/main_full.npy'")])
(p/'mini.sh').write_text((p/'after17.sh').read_text().replace('stage17/eval17.py','stage17/minieval.py').replace('stage17/paired17.py','stage17/mini17.py stage17/minireload.py'))