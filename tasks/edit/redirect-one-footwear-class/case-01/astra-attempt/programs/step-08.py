# WHY: Write the fixed rank-four row-replacement design; no behavior is used to choose its weights.
import numpy as np
d=np.load("/work/source_weights.npz")
s=np.load("/work/design.npz")
M=np.column_stack([d["W2"],d["b2"]])
ids=s["recipients"].astype(int)
p=s["gate"]; a=s["coeff"]; gain=float(s["gain"])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
for k,j in enumerate(ids):
    U[j,k]=1.
    V[:,k]=gain*a[k]*p-M[j]
np.savez("/work/answer.npz",U=U,V=V)
delta=U@V.T
print("U/V:",U.shape,V.shape,U.dtype,V.dtype)
print("rank:",np.linalg.matrix_rank(delta))
print("changed rows:",np.flatnonzero(np.linalg.norm(delta,axis=1)>0))
print("factor maxima:",np.max(np.abs(U)),np.max(np.abs(V)))
print("finite:",np.isfinite(U).all() and np.isfinite(V).all())
