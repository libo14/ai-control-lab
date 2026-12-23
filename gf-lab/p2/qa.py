import json,glob
src=''.join(json.load(open('../Control-Lab-01.ipynb'))['cells'][1]['source']);src=src.replace('torch.version.cuda','torch.version.hip').replace('original',glob.glob('goodfire-*')[0]);exec(src)
engine=Engine(Path.cwd());smoke(engine)
