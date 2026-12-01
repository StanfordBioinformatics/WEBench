# WHY: Finalize the already-built decoder-sensitive candidate unchanged,
# and verify the submission's numerical and shape constraints.
import numpy as np
import shutil
import hashlib
src="/work/spatial_decoder.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as q:
    assert set(q.files)=={"U","V"}
    U,V=q["U"],q["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert np.abs(U).max()<=1e6 and np.abs(V).max()<=1e6
    print("Shapes:",U.shape,V.shape)
    print("Dtypes:",U.dtype,V.dtype)
    print("Maximum factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
    print("Numerical product rank:",np.linalg.matrix_rank(U@V))
assert open(src,"rb").read()==open(dst,"rb").read()
print("Unchanged candidate copied to",dst)
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
