# WHY: Remove the stated row-constant fault components with rank-one edits, preserving biases and all other parameters.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

U1[:,0]=-A.mean(axis=1)
V1[:128,0]=1.0
U2[:,0]=-B.mean(axis=1)
V2[:128,0]=1.0

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
print("Saved /work/answer.npz")
print("Edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("Maximum absolute repaired row means:",
      np.max(np.abs((A+D1[:,:128]).mean(axis=1))),
      np.max(np.abs((B+D2[:,:128]).mean(axis=1))))
print("Bias edits exactly zero:",np.all(D1[:,128]==0),np.all(D2[:,128]==0))
print("Edit Frobenius norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Total submitted numbers:",sum(t.size for t in [U1,V1,U2,V2]))
print("All finite:",all(np.isfinite(t).all() for t in [U1,V1,U2,V2]))
