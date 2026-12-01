# WHY: Copy the selected, previously constructed candidate unchanged into the submission file.
import numpy as np, shutil, hashlib
src="/work/gate_decoder.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as A:
    assert set(A.files)=={"U","V"}
    U,V=A["U"],A["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max())<=1e6
    print("Shapes:",U.shape,V.shape)
    print("Dtypes:",U.dtype,V.dtype)
    print("Numerical rank:",np.linalg.matrix_rank(U@V))
    print("Maximum factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("Unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
