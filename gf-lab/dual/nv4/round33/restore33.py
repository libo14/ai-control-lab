from pathlib import Path as P
import shutil,hashlib,sys
from verify33 import verify
sha={'full':'00771d9f10c92c18afe86b675035f9340d6d3690a88686f6db831b309e5392f1','light':'b54602bc6389501cdb7fffe6e1ecf5e0421902c8f5c4d7006ace3f9471098174'}
k=sys.argv[1];p=P.home()/'Downloads'/f'A10-R33-{k}.zip'
assert hashlib.sha256(p.read_bytes()).hexdigest()==sha[k]
shutil.copyfile(p,p.name);verify(P(p.name))
