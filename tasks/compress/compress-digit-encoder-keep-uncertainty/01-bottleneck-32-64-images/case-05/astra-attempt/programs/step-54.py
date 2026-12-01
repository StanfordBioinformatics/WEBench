# WHY: Copy the selected prebuilt candidate and verify its submission constraints without network execution.
import numpy as np
import shutil
import hashlib
import json

src = "/work/spatial_head.npz"
dst = "/work/answer.npz"
shutil.copyfile(src, dst)
with np.load(dst) as A:
    assert set(A.files) == {"U", "V"}
    for key, shape in [("U", (128,32)), ("V", (32,64))]:
        arr = A[key]
        assert arr.shape == shape and arr.dtype == np.float64
        assert np.isfinite(arr).all() and np.max(np.abs(arr)) <= 1e6
        print(key, "shape", arr.shape, "dtype", arr.dtype,
              "max_abs", float(np.max(np.abs(arr))))
    print("Product numerical rank", np.linalg.matrix_rank(A["U"] @ A["V"]))
with open(src, "rb") as f:
    source_hash = hashlib.sha256(f.read()).hexdigest()
with open(dst, "rb") as f:
    answer_hash = hashlib.sha256(f.read()).hexdigest()
assert source_hash == answer_hash
print("Unchanged candidate SHA256", answer_hash)
print("Selected design: spatial-covariance, head-aware rank-32 weighted SVD.")
print("Measurements: source passes 1–4 and 29–33; selected candidate passes 21–24 and 44–48.")
print("Stochastic reconstruction loss was not measured.")
