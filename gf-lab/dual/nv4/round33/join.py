from pathlib import Path as P
import hashlib
from verify33 import verify
p=P('A10-R33-full.zip')
with P('download.tmp').open('wb') as out:
 for i in range(9):
  f=P.home()/'Downloads'/f'A10-R33-s{i}.part'
  out.write(f.read_bytes())
assert hashlib.sha256(P('download.tmp').read_bytes()).hexdigest()=='00771d9f10c92c18afe86b675035f9340d6d3690a88686f6db831b309e5392f1'
P('download.tmp').replace(p)
verify(p)
