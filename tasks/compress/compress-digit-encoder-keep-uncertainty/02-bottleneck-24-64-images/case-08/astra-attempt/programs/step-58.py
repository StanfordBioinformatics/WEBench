# WHY: Copy the selected prebuilt candidate unchanged and verify algebraic/schema requirements.
import numpy as np, shutil, hashlib, json
from pathlib import Path
src=Path("/work/candidate_21.npz")
dst=Path("/work/answer.npz")
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
U,V=f["U"],f["V"]
assert U.shape==(128,24) and V.shape==(24,64)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.all(np.isfinite(U)) and np.all(np.isfinite(V))
assert max(np.max(np.abs(U)),np.max(np.abs(V)))<=1e6
print("Shapes and dtypes:", U.shape,U.dtype,V.shape,V.dtype)
print("Maximum absolute entries:",np.max(np.abs(U)),np.max(np.abs(V)))
print("Product rank:",np.linalg.matrix_rank(U@V))
print("Unchanged candidate copy:",src.read_bytes()==dst.read_bytes())
print("SHA256:",hashlib.sha256(dst.read_bytes()).hexdigest())
