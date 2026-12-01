# WHY: Copy the selected, previously constructed candidate unchanged and verify its numerical structure.
import numpy as np, shutil, hashlib
src="/work/hybrid_joint_mean.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
A=np.load(dst)
assert set(A.files)=={"U","V"}
U,V=A["U"],A["V"]
assert U.shape==(128,32) and V.shape==(32,64)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
print("Shapes:",U.shape,V.shape)
print("Maximum absolute entries:",np.max(np.abs(U)),np.max(np.abs(V)))
print("Numerical product rank:",np.linalg.matrix_rank(U@V))
print("Unchanged candidate copy:",
      hashlib.sha256(open(src,"rb").read()).hexdigest()
      ==hashlib.sha256(open(dst,"rb").read()).hexdigest())
