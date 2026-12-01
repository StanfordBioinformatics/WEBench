# WHY: Select an already-built candidate without refitting and validate submission tensors.
import numpy as np, shutil, hashlib, json
from pathlib import Path
src="/work/smooth_correlated.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as f:
    assert set(f.files)=={"U","V"}
    U,V=f["U"],f["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.max(np.abs(U)),np.max(np.abs(V)))<=1e6
    print("Shapes:",U.shape,V.shape)
    print("Dtypes:",U.dtype,V.dtype)
    print("Maximum absolute entry:",max(abs(U).max(),abs(V).max()))
    print("Numerical rank of product:",np.linalg.matrix_rank(U@V))
print("Byte-identical to pre-EXECUTE candidate:",
      Path(src).read_bytes()==Path(dst).read_bytes())
print("SHA256:",hashlib.sha256(Path(dst).read_bytes()).hexdigest())
