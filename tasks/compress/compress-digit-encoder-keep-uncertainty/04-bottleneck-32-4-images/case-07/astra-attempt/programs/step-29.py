# WHY: Copy the selected, already-built candidate unchanged into the required submission file and verify its algebraic constraints.
import numpy as np, shutil, hashlib
src='/work/bias_hybrid.npz'; dst='/work/answer.npz'
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={'U','V'}
assert f['U'].shape==(128,32) and f['V'].shape==(32,64)
for k in ['U','V']:
    assert f[k].dtype==np.float64
    assert np.isfinite(f[k]).all()
    assert np.max(np.abs(f[k]))<=1e6
    print(k,'shape',f[k].shape,'dtype',f[k].dtype,'max magnitude',np.max(np.abs(f[k])))
print('Product rank:',np.linalg.matrix_rank(f['U']@f['V']))
print('Unchanged candidate:',open(src,'rb').read()==open(dst,'rb').read())
print('SHA256:',hashlib.sha256(open(dst,'rb').read()).hexdigest())
