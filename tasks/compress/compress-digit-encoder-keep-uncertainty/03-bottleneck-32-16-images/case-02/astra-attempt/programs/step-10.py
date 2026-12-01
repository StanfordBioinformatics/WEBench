# WHY: Install the already-evaluated, analytically constructed candidate and verify tensor constraints.
import numpy as np, shutil
src="/work/hybrid_mean_exact.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
for name in f.files:
    assert f[name].dtype==np.float64
    assert np.isfinite(f[name]).all()
    assert np.max(np.abs(f[name]))<=1e6
print("Saved",dst)
print("Product rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Maximum factor magnitude:",max(np.abs(f["U"]).max(),np.abs(f["V"]).max()))
