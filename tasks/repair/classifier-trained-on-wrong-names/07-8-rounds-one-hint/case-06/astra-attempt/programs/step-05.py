# WHY: construct_row_center_repair — analytically remove the stated row-offset fault using weight means only.
import numpy as np
z = np.load("/work/weights.npz")
A = np.asarray(z["fc1_w"], dtype=np.float64)
B = np.asarray(z["fc2_w"], dtype=np.float64)

U1 = np.zeros((128,12), dtype=np.float64)
V1 = np.zeros((129,12), dtype=np.float64)
U2 = np.zeros((12,12), dtype=np.float64)
V2 = np.zeros((129,12), dtype=np.float64)

U1[:,0] = -A.mean(axis=1)
V1[:128,0] = 1.0
U2[:,0] = -B.mean(axis=1)
V2[:128,0] = 1.0

np.savez("/work/answer.npz", U1=U1, V1=V1, U2=U2, V2=V2)

for k, M, U, V in [(1,A,U1,V1),(2,B,U2,V2)]:
    delta = U @ V.T
    repaired = M + delta[:,:128]
    print("layer",k,
          "edit rank",np.linalg.matrix_rank(delta),
          "edit Frobenius norm",np.linalg.norm(delta),
          "max absolute repaired row mean",np.max(np.abs(repaired.mean(axis=1))),
          "max absolute bias change",np.max(np.abs(delta[:,-1])))
print("All finite:", all(np.isfinite(a).all() for a in (U1,V1,U2,V2)))
print("Submitted numbers:",sum(a.size for a in (U1,V1,U2,V2)))
