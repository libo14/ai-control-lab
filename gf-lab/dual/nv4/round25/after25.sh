set -eu
export OMP_NUM_THREADS=4
for i in {1..360}; do
 if grep -q CAUSAL_DONE gpu.log; then break; fi
 sleep 5
done
grep -q CAUSAL_DONE gpu.log
sleep 6
python -u qwen25.py >qwen.log 2>&1
python -u goodfire25.py >goodfire.log 2>&1
python -m zipfile -c /mnt/workspace/A10-25.zip *.py *.sh *.json *.sha256 *.npz *.log
sha256sum /mnt/workspace/A10-25.zip
