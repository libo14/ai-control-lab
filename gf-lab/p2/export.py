import pathlib,zipfile,sys
with zipfile.ZipFile('../'+sys.argv[1]+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in [*pathlib.Path('.').glob('*'),*pathlib.Path('resume').glob('*')]:
  if not p.is_file():continue
  if p.suffix in ('.py','.json','.csv','.jsonl') or (p.parent.name=='resume' and p.suffix=='.log' and p.stem not in ['download','pip']):z.write(p)
