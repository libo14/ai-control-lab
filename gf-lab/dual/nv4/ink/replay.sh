#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
d=$(mktemp -d /tmp/ink-replay.XXXXXX)
python -m pip install --target "$d" --no-deps transformers==5.27.1 huggingface_hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0
export PYTHONPATH="$d" HF_DEACTIVATE_ASYNC_LOAD=1 OMP_NUM_THREADS=5
f="$d/transformers/models/inkling2_loop/modeling_inkling2_loop.py"
sed -i 's/self.gate_up_proj\[expert_idx\]/self.gate_up_proj[expert_idx].to(current_state.device)/;s/self.down_proj\[expert_idx\]/self.down_proj[expert_idx].to(current_state.device)/' "$f"
test -s /tmp/ink2/model-00001-of-00001.safetensors || modelscope download --model thinkingmachines/Inkling-2-Mini --local_dir /tmp/ink2
mkdir "$d/output"
echo "Results: $d/output"
cd "$d/output"
python -u "$OLDPWD/chat.py"
