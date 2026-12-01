# WHY: Copy the selected prebuilt candidate unchanged and verify its numerical schema and rank budget.
import numpy as np, shutil, hashlib
src="/work/full_t75_g2.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
z=np.load(dst)
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,8) and z["V"].shape==(8,129)
for k in z.files:
    assert z[k].dtype==np.float64
    assert np.isfinite(z[k]).all()
    assert np.max(np.abs(z[k]))<=1e6
print("Maximum magnitudes", {k:float(np.max(np.abs(z[k]))) for k in z.files})
print("Edit rank",np.linalg.matrix_rank(z["U"]@z["V"]))
print("Identical to tested candidate",
      hashlib.sha256(open(src,"rb").read()).digest()
      ==hashlib.sha256(open(dst,"rb").read()).digest())
