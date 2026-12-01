# WHY: Copy the selected, already-built candidate unchanged into the submission file and verify its tensor constraints.
import numpy as np, shutil, hashlib
src="/work/shr_joint.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
q=np.load(dst)
assert set(q.files)=={"U","V"}
assert q["U"].shape==(128,32) and q["V"].shape==(32,64)
for key in ("U","V"):
    a=q[key]
    assert a.dtype==np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    print(key,a.shape,a.dtype,"max_abs",float(np.max(np.abs(a))))
print("Matrix rank:",np.linalg.matrix_rank(q["U"]@q["V"]))
print("Unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
