from pathlib import Path
import zipfile,json,io,numpy as np,hashlib
def npz(z,k):return np.load(io.BytesIO(z.read(k+'.npz')))
def j(z,k):return json.loads(z.read(k+'.json'))
out={}
for t in ['q4','ink']:
 p=Path('Extra28-'+t+'.zip')
 if not p.exists():continue
 if Path('Backup28-q4-index.json').exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(Path('Backup28-q4-index.json').read_bytes())[p.name][1]
 base=zipfile.ZipFile('Evidence28-'+t+'.zip')
 z=zipfile.ZipFile(p)
 d='extra_'+t+'/'
 assert z.testzip() is None
 rows=j(z,d+'records')
 assert [r['ab'] for r in rows[:96]]==[r['ab'] for r in j(base,'new28')[-96:]]
 fs=[npz(z,d+f'cross{i:04}') for i in range(0,384,8)]
 def cat(k):return np.concatenate([f[k] for f in fs])
 assert np.array_equal(cat('ix'),np.arange(384))
 score=npz(z,d+'score')
 a=cat('a').reshape(4,96,2)
 np.testing.assert_array_equal(a,score['a'])
 x=cat('x')
 assert np.isfinite(x).all()
 probe=npz(base,'probe'+str(x.shape[1]-1))
 u=x[:,-1]-probe['mu']
 s=(u/np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1e-8))@probe['w']+probe['c']
 np.testing.assert_allclose(s.reshape(4,96),score['score'],atol=1e-7)
 old=npz(base,'extract_new')['a'][-96:]
 pred=old.argmax(1)
 assert np.array_equal(npz(base,'extract_new')['length'][-96:],cat('length')[:96])
 new=a[0].argmax(1)
 y=score['y']
 out[t]=dict(shape=list(x.shape),main_max=j(base,'spec')['mx'],extra_max=j(z,d+'spec')['mx'],changed=int(sum(pred!=new)),lost=int(sum((pred==y)&(new!=y))),gained=int(sum((pred!=y)&(new==y))),repeat_max=float(abs(a[0]-a[1]).max()))
print(out)
Path('crosscheck26.json').write_text(json.dumps(out,indent=2))
