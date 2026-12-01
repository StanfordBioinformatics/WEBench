# WHY: Remove the disclosed row-constant nuisance components with rank-one edits.
import numpy as np

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
m1=A.mean(axis=1)
m2=B.mean(axis=1)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

U1[:,0]=-m1
V1[:128,0]=1.0
U2[:,0]=-m2
V2[:128,0]=1.0
# The final entries of V1 and V2 remain zero, preserving both biases.

path="/work/answer.npz"
np.savez(path,U1=U1,V1=V1,U2=U2,V2=V2)

for name,old,U,V in [("fc1",A,U1,V1),("fc2",B,U2,V2)]:
    delta=U@V.T
    repaired=old+delta[:,:128]
    print(name,
          "edit rank:",np.linalg.matrix_rank(delta),
          "edit norm:",np.linalg.norm(delta),
          "max absolute repaired row mean:",np.max(np.abs(repaired.mean(1))),
          "max absolute bias change:",np.max(np.abs(delta[:,128])))
with np.load(path) as z:
    print("Saved:",path)
    print("Keys:",z.files)
    print("Total numbers:",sum(z[k].size for k in z.files))
    print("All float64 and finite:",all(z[k].dtype==np.float64 and np.isfinite(z[k]).all() for k in z.files))
