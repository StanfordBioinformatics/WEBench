# WHY: Copy the selected, already-measured candidate unchanged and verify its numerical schema.
import numpy as np, shutil, hashlib
src="/work/candidates/03_angular_S0.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"A","B","b2p"}
for name,shape in [("A",(128,6)),("B",(6,128)),("b2p",(128,))]:
    a=f[name]
    assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all()
    print(name,a.shape,a.dtype,"max_abs",float(np.abs(a).max()))
assert open(src,"rb").read()==open(dst,"rb").read()
print("Product numerical rank:",np.linalg.matrix_rank(f["A"]@f["B"]))
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
