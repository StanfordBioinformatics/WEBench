# WHY: Construct the hint-based repair using weight statistics only; preserve within-set output-row contrasts.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
M=np.asarray(W["mislabel_matrix"],dtype=np.float64)
S=np.flatnonzero(M.sum(axis=1)>0)
T=np.flatnonzero(M.sum(axis=0)>0)
assert len(S)==9 and len(T)==3
assert np.array_equal(np.sort(np.r_[S,T]),np.arange(12))

# fc1: remove each row's constant weight component, with the same correction
# to its bias. This is a single outer product in the augmented matrix.
row_constants=A.mean(axis=1)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-row_constants
V1[:,0]=1.0

# fc2: estimate the shared suppression from the nine affected affine rows.
# Recipient constants are estimated jointly, preserving their differences.
C=np.column_stack([B,b])
shared_source=C[S].mean(axis=0)
recipient_constant=B[T].mean()
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U2[S,0]=-1.0
V2[:,0]=shared_source
U2[T,1]=-1.0
V2[:,1]=recipient_constant

path=Path("/work/answer.npz")
np.savez(path,U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
C1=np.column_stack([A,a])+D1
C2=C+D2
print("Saved",path)
print("Edited-layer ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("Submitted numbers:",sum(x.size for x in [U1,V1,U2,V2]))
print("fc1 maximum absolute repaired weight-row mean:",np.abs(C1[:,:128].mean(1)).max())
print("fc2 source common component norm after repair:",np.linalg.norm(C2[S].mean(0)))
print("fc2 recipient common weight mean after repair:",C2[T,:128].mean())
print("fc2 repaired row weight means:",C2[:,:128].mean(1))
print("fc2 repaired biases:",C2[:,128])
print("Source pairwise contrast preservation error:",
      np.max(np.abs((C2[S]-C2[S[0]])-(C[S]-C[S[0]]))))
print("Recipient pairwise contrast preservation error:",
      np.max(np.abs((C2[T]-C2[T[0]])-(C[T]-C[T[0]]))))
assert all(np.isfinite(x).all() for x in [U1,V1,U2,V2])
assert sum(x.size for x in [U1,V1,U2,V2])==4776
assert np.linalg.matrix_rank(D1)<=12 and np.linalg.matrix_rank(D2)<=12
