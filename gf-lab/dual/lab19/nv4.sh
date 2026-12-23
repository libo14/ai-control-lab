set -eu
test "$(find -L lab19/av lab19/ar -name 'model-*.safetensors' -type f | wc -l)" -eq 7
mkdir -p nv4
for f in av ar h21.npy pairs21.json tf.py;do test -L "nv4/$f" || ln -s "../lab19/$f" nv4/;done
cp lab19/bench.py nv4/
sed -e "s/Path('lab19')/Path('nv4')/" -e 's/,48)/,4)/g;s/i+48/i+4/g;s/,32)/,4)/g;s/i+32/i+4/g' lab19/official.py >nv4/run.py
echo >>nv4/run.py
echo "print('peak MiB',t.cuda.max_memory_allocated()/1048576)" >> nv4/run.py
python -u nv4/run.py av
python -u nv4/run.py ar
python nv4/bench.py
