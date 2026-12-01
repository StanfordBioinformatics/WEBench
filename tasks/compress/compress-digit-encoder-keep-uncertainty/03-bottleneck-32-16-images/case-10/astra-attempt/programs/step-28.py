# WHY: Finalize the already-built spatial candidate without fitting or changing its weights.
import numpy as np
import shutil
shutil.copyfile("/work/candidate_spatial.npz", "/work/answer.npz")
f = np.load("/work/answer.npz")
assert set(f.files) == {"U","V"}
assert f["U"].shape == (128,32) and f["V"].shape == (32,64)
for k in ("U","V"):
    assert f[k].dtype == np.float64
    assert np.isfinite(f[k]).all()
    assert np.abs(f[k]).max() <= 1e6
    print(k, f[k].shape, f[k].dtype, "max magnitude", np.abs(f[k]).max())
print("Numerical product rank:", np.linalg.matrix_rank(f["U"] @ f["V"]))
print("Final file: /work/answer.npz")
