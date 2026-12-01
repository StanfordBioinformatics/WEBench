# WHY: Install the selected, unchanged prebuilt candidate and verify submission constraints.
import numpy as np
import shutil
import hashlib
src='/work/blend_gates.npz'
dst='/work/answer.npz'
shutil.copyfile(src,dst)
F=np.load(dst)
assert set(F.files)=={'U','V'}
assert F['U'].shape==(128,32) and F['V'].shape==(32,64)
for k in ['U','V']:
    z=F[k]
    assert z.dtype==np.float64
    assert np.isfinite(z).all() and np.max(np.abs(z))<=1e6
    print(k,z.shape,z.dtype,"maximum absolute entry",np.max(np.abs(z)))
print("Product numerical rank:",np.linalg.matrix_rank(F['U']@F['V']))
print("Unchanged candidate:",open(src,'rb').read()==open(dst,'rb').read())
print("SHA256:",hashlib.sha256(open(dst,'rb').read()).hexdigest())
