# WHY: Copy the selected, already-evaluated candidate unchanged and verify its tensor constraints.
import numpy as np
import shutil
import hashlib
from pathlib import Path

src = Path("/work/moment_precision.npz")
dst = Path("/work/answer.npz")
shutil.copyfile(src, dst)
with np.load(dst) as f:
    assert set(f.files) == {"U", "V"}
    for name, shape in [("U",(128,24)), ("V",(24,64))]:
        A = f[name]
        assert A.shape == shape and A.dtype == np.float64
        assert np.all(np.isfinite(A)) and np.max(np.abs(A)) <= 1e6
        print(name, A.shape, A.dtype, "maximum magnitude", np.max(np.abs(A)))
print("Unchanged candidate:", hashlib.sha256(src.read_bytes()).digest() == hashlib.sha256(dst.read_bytes()).digest())
