# WHY: Save the selected, already-evaluated candidate unchanged and verify its tensor constraints.
import numpy as np, shutil, hashlib
source="/work/geometry_kl.npz"
target="/work/answer.npz"
shutil.copyfile(source,target)
f=np.load(target)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,24) and f["V"].shape==(24,64)
for key in ["U","V"]:
    A=f[key]
    assert A.dtype==np.float64
    assert np.isfinite(A).all()
    assert np.max(np.abs(A))<=1e6
    print(key,A.shape,A.dtype,"maximum magnitude",float(np.max(np.abs(A))))
assert open(source,"rb").read()==open(target,"rb").read()
print("Saved unchanged evaluated candidate:",target)
print("SHA256",hashlib.sha256(open(target,"rb").read()).hexdigest())
