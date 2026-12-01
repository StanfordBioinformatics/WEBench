# WHY: Construct a weight-only repair by removing the measured constant component of each head row.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
m1=A.mean(axis=1)
m2=B.mean(axis=1)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-m1
V1[:,0]=1.0
U2[:,0]=-m2
V2[:,0]=1.0

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

for name,T,b,U,V in [
    ("fc1",A,np.asarray(W["fc1_b"]),U1,V1),
    ("fc2",B,np.asarray(W["fc2_b"]),U2,V2)
]:
    delta=U@V.T
    repaired=np.column_stack([T,b])+delta
    print(name, "edit rank",np.linalg.matrix_rank(delta),
          "edit Frobenius norm",np.linalg.norm(delta),
          "max absolute repaired weight-row mean",
          np.max(np.abs(repaired[:,:128].mean(axis=1))),
          "bias correction norm",np.linalg.norm(delta[:,-1]))
with np.load("/work/answer.npz") as z:
    assert set(z.files)=={"U1","V1","U2","V2"}
    assert all(z[k].dtype==np.float64 and np.isfinite(z[k]).all() for k in z.files)
    print("submitted numbers",sum(z[k].size for k in z.files))
print("Saved /work/answer.npz; no network evaluations performed.")
