# WHY: Copy the selected, already-evaluated factorization without altering its weights.
import numpy as np, shutil, hashlib
src="/work/paths.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,24) and f["V"].shape==(24,64)
for name in ("U","V"):
    assert f[name].dtype==np.float64
    assert np.isfinite(f[name]).all()
    assert np.max(np.abs(f[name]))<=1e6
print("Shapes:",f["U"].shape,f["V"].shape)
print("Product rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Largest entry:",max(np.max(np.abs(f["U"])),np.max(np.abs(f["V"]))))
print("Identical to evaluated candidate:",
      open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
