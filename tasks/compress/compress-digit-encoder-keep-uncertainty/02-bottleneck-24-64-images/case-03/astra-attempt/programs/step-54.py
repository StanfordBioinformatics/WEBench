# WHY: Copy the selected, previously built candidate unchanged and verify submission constraints.
import numpy as np, shutil, hashlib
shutil.copyfile("/work/c06.npz", "/work/answer.npz")
f = np.load("/work/answer.npz")
assert set(f.files) == {"U","V"}
assert f["U"].shape == (128,24) and f["V"].shape == (24,64)
for name in ["U","V"]:
    v = f[name]
    assert v.dtype == np.float64
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6
    print(name, v.shape, v.dtype, "max_abs", np.max(np.abs(v)))
print("Product numerical rank:", np.linalg.matrix_rank(f["U"] @ f["V"]))
for path in ["/work/c06.npz", "/work/answer.npz"]:
    print(path, hashlib.sha256(open(path,"rb").read()).hexdigest())
