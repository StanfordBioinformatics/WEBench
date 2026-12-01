# WHY: Copy the selected, previously constructed candidate unchanged and verify
# its structural constraints. This does not run or fit a network.
import numpy as np
import shutil
import hashlib
from pathlib import Path

src = "/work/c04_cross15.npz"
dst = "/work/answer.npz"
shutil.copyfile(src, dst)
with np.load(dst) as z:
    assert set(z.files) == {"U", "V"}
    U, V = z["U"], z["V"]
    assert U.shape == (128,32) and V.shape == (32,64)
    assert U.dtype == np.float64 and V.dtype == np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max()) <= 1e6
    print("Shapes:", U.shape, V.shape)
    print("Dtypes:", U.dtype, V.dtype)
    print("Largest absolute entry:", max(np.abs(U).max(),np.abs(V).max()))
    print("Numerical product rank:", np.linalg.matrix_rank(U@V))
assert Path(src).read_bytes() == Path(dst).read_bytes()
print("Unchanged candidate copy; SHA256:", hashlib.sha256(Path(dst).read_bytes()).hexdigest())
