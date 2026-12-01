# WHY: Construct rank-one affine-row demeaning edits, targeting the stated constant-row fault without using network behavior.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
A=np.column_stack((np.asarray(W["fc1_w"]),np.asarray(W["fc1_b"]))).astype(np.float64)
B=np.column_stack((np.asarray(W["fc2_w"]),np.asarray(W["fc2_b"]))).astype(np.float64)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-A.mean(axis=1)
V1[:,0]=1.0
U2[:,0]=-B.mean(axis=1)
V2[:,0]=1.0
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
for name, original, delta in [
    ("fc1",A,U1@V1.T),
    ("fc2",B,U2@V2.T)
]:
    repaired=original+delta
    print(name,
          "edit rank",np.linalg.matrix_rank(delta),
          "max absolute repaired affine-row mean",np.abs(repaired.mean(1)).max(),
          "removed squared-weight fraction",np.sum(delta**2)/np.sum(original**2),
          "edit Frobenius norm",np.linalg.norm(delta),
          "finite",np.isfinite(repaired).all())
    # Row-centering changes only the constant direction.
    original_contrasts=original-original.mean(1,keepdims=True)
    repaired_contrasts=repaired-repaired.mean(1,keepdims=True)
    print("max contrast change",np.abs(original_contrasts-repaired_contrasts).max())
print("saved /work/answer.npz")
