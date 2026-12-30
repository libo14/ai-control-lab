"""Apply the A10 expert transfer adjustment to the temporary copy only."""
import hashlib
from pathlib import Path
p=Path('/tmp/ink30/transformers/models/inkling2_loop/modeling_inkling2_loop.py')
assert p.resolve().is_relative_to(Path('/tmp/ink30').resolve())
src=p.read_text()
for key in ('gate_up_proj','down_proj'):
 term='self.'+key+'[expert_idx]'
 if term+'.to(current_state.device)' not in src:
  src=src.replace(term,term+'.to(current_state.device)')
 assert term+'.to(current_state.device)' in src
p.write_text(src)
print(hashlib.sha256(p.read_bytes()).hexdigest())

