# WHY: Copy the selected, unchanged member of the prebuilt candidate family into
# the submission schema and verify its tensor constraints.
import numpy as np, shutil, hashlib
src="/work/candidates/robust_balanced.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
for name in ["U","V"]:
    z=f[name]
    assert z.dtype==np.float64
    assert np.isfinite(z).all() and np.max(np.abs(z))<=1e6
    print(name,z.shape,z.dtype,"max abs",np.max(np.abs(z)))
print("Product numerical rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Unchanged candidate:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
