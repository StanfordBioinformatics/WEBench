# WHY: Copy the selected, previously constructed candidate without modifying its
# weights, then verify the submission's numerical and structural requirements.
import numpy as np, shutil, hashlib
shutil.copyfile("/work/mix50_03.npz", "/work/answer.npz")
f = np.load("/work/answer.npz")
assert set(f.files) == {"U","V"}
assert f["U"].shape == (128,32)
assert f["V"].shape == (32,64)
for k in ("U","V"):
    assert f[k].dtype == np.float64
    assert np.isfinite(f[k]).all()
    assert np.max(np.abs(f[k])) <= 1e6
    print(k, f[k].shape, f[k].dtype, "max magnitude", np.max(np.abs(f[k])))
print("Product numerical rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
