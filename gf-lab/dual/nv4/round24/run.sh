#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=5 HF_DEACTIVATE_ASYNC_LOAD=1
d=/tmp/ink24
if ! test -f "$d/.ready"; then
 python -m pip install --no-deps --target "$d" transformers==5.27.1 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0
 f="$d/transformers/models/inkling2_loop/modeling_inkling2_loop.py"
 sed -i 's/self.gate_up_proj\[expert_idx\]/self.gate_up_proj[expert_idx].to(current_state.device)/;s/self.down_proj\[expert_idx\]/self.down_proj[expert_idx].to(current_state.device)/' "$f"
 grep -q 'gate_up_proj\[expert_idx\].to(current_state.device)' "$f"
 touch "$d/.ready"
fi
python diagnose.py
python bench.py
python external.py /mnt/workspace/gf-amd-1216 --materialize
sha256sum diag.json bench.json external_index.json > manifest.sha256
if ! test -f factor.json; then
 PYTHONPATH="$d" python -u capture24.py diag
 python -u frozen.py
 python score24.py diag
fi
if ! test -f benchmark.json; then
 PYTHONPATH="$d" python -u capture24.py bench external
 python score24.py bench
 python -c "import compare; compare.external()"
fi
python -u train24.py
python compare.py
