# WHY: Save the fixed polynomial-geometry factors unchanged and verify submission constraints.
import numpy as np
from pathlib import Path
src=Path('/work/polynomial_geometry.npz')
dst=Path('/work/answer.npz')
dst.write_bytes(src.read_bytes())
f=np.load(dst)
assert set(f.files)=={'U','V'}
assert f['U'].shape==(128,32) and f['V'].shape==(32,64)
assert f['U'].dtype==np.float64 and f['V'].dtype==np.float64
assert all(np.isfinite(f[k]).all() and np.max(np.abs(f[k]))<=1e6 for k in f.files)
print('Factor maxima:',{k:np.max(np.abs(f[k])) for k in f.files})
print('Product numerical rank:',np.linalg.matrix_rank(f['U']@f['V']))
for label,indices in [('calibration',[3]),('translations',range(4,8)),('hand_drawn',range(8,13))]:
    kvals=[];deltas=[];refs=[]
    for i in indices:
        p=np.load(f'/work/pass_{i}.npz')
        path='/work/cal.npy' if i==3 else (f'/work/translated_{i-4}.npy' if i<8 else f'/work/drawn_{i-8}.npy')
        X=np.load(path)
        mt,lt=p['source__mean'],p['source__logvar']
        m,l=p['polynomial_geometry__mean'],p['polynomial_geometry__logvar']
        kvals.extend(np.sum(np.expm1(lt-l)+(m-mt)**2*np.exp(-l)+l-lt,axis=1)/16)
        rt=np.sum((X-p['source__decoded'])**2,axis=1)
        deltas.extend(np.sum((X-p['polynomial_geometry__decoded'])**2,axis=1)-rt)
        refs.extend(rt)
    print(label,'mean KL',np.mean(kvals),'max KL',np.max(kvals),
          'relative deterministic reconstruction delta',np.sum(deltas)/np.sum(refs))
print('Saved /work/answer.npz')
