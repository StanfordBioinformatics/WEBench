# WHY: Copy the selected, previously evaluated rank-32 candidate unchanged
# into the required submission file and verify its tensor constraints.
import numpy as np, shutil, hashlib
src="/work/candidates/mix_spatial__joint_gates.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
z=np.load(dst)
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,32) and z["V"].shape==(32,64)
for name in ("U","V"):
    a=z[name]
    assert a.dtype==np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    print(name,"shape",a.shape,"dtype",a.dtype,"maximum magnitude",np.max(np.abs(a)))
assert open(src,"rb").read()==open(dst,"rb").read()
print("Copied exactly; SHA256",hashlib.sha256(open(dst,"rb").read()).hexdigest())
print("Product numerical rank",np.linalg.matrix_rank(z["U"]@z["V"]))
