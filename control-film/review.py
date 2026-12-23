from pathlib import Path
import numpy as np,sys,time
import difflib,re
sys.path.insert(0,'lib')
import sherpa_onnx as sh
p='sherpa-onnx-paraformer-zh-int8-2025-10-07/'
model=sh.OfflineRecognizer.from_paraformer(paraformer=p+'model.int8.onnx',tokens=p+'tokens.txt',num_threads=2)
with open('check.txt','w',encoding='utf8') as out:
 for i,s in enumerate(Path('narration.txt').read_text('utf8').strip().split('\n\n')):
  for j,l in enumerate(s.splitlines()):
   f=Path(f'take{i:02}-{j}.npy')
   while not f.exists():time.sleep(1)
   x=model.create_stream()
   x.accept_waveform(24000,np.pad(np.load(f),(6000,7000)))
   model.decode_stream(x)
   a=x.result.text.replace(' ','')
   b=re.sub('[，。？！、]','',l)
   if a!=b:print(f.stem,round(difflib.SequenceMatcher(None,b,a).ratio(),2),b,a,file=out,flush=True)

