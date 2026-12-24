set -eu
export HF_DEACTIVATE_ASYNC_LOAD=1 OMP_NUM_THREADS=5
for ((i=0;i<600;i++)); do
 if test -s summary.json; then break; fi
 sleep 12
done
test -s summary.json
python validate24.py
python probes24.py > probes.log
PYTHONPATH=/tmp/ink24 python -u padding24.py
python bundle.py
