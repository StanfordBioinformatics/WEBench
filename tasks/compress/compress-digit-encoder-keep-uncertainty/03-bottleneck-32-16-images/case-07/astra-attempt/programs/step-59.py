# WHY: Copy the selected prebuilt candidate unchanged into the required submission schema and verify numerical constraints.
import numpy as np, shutil, hashlib
src="/work/candidate_11.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
z=np.load(dst)
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,32) and z["V"].shape==(32,64)
for name in ["U","V"]:
    a=z[name]
    assert a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"max_abs",float(np.max(np.abs(a))))
print("Product numerical rank:",np.linalg.matrix_rank(z["U"]@z["V"]))
print("Unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
