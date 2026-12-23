import os,sys,json,pathlib,shutil,hashlib,subprocess
P=pathlib.Path;os.chdir(P(__file__).resolve().parent)
for x in json.load(open('heads.json')):
 f=P(x['path']).name
 with open(f,'rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==x['sha256'],f
print('8 checkpoint files verified',flush=True)
for name in ['main','q4','main_z','q4_z']:
 src=P('resume')/(name+'_full.npy');dest=P('/tmp')/(name+'.npy')
 if not dest.exists():shutil.copyfile(src,dest)
print('activations ready',flush=True)
if '--chat' in sys.argv:
 if not P('/tmp/gf-hf/transformers').exists():subprocess.check_call([sys.executable,'-m','pip','install','--target','/tmp/gf-hf','--no-deps','transformers==5.27.1','tokenizers==0.23.3','huggingface_hub==2.7.0','safetensors==0.8.0'])
 if not all((P('/tmp/gf-q4')/f).is_file() for f in json.load(open('resume/qhash.json'))):
  import time
  code=P('qstage.py').read_text().replace("'resume/qhash.json'","'resume/reloaded.json'");proc=subprocess.Popen([sys.executable,'-u','-c',code]);expected=json.load(open('resume/qhash.json'))
  while not all((P('/tmp/gf-q4')/f).is_file() for f in expected):
   if proc.poll()!=None:raise RuntimeError('staging failed')
   time.sleep(3)
  time.sleep(2);assert json.load(open('resume/reloaded.json'))==expected
 os.environ['PYTHONPATH']='/tmp/gf-hf';os.execv(sys.executable,[sys.executable,'-u','q4.py','--chat'])
