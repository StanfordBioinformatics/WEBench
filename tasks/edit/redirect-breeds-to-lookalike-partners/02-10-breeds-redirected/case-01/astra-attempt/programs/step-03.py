# WHY: Measure a weight-only source/target decomposition for a preservation-oriented analytic merge.
import numpy as np
Z=np.load("/work/weight_snapshot.npz")
A=Z["fc2_w"]; b=Z["fc2_b"]; R=Z["redirect"].astype(int)
C=A-A.mean(axis=0)
S=C[R[:,0]]
T=C[R[:,1]]
Q=S@np.linalg.pinv(T)
E=S-Q@T
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("retained-row singular values:",np.linalg.svd(T,compute_uv=False))
print("source residual singular values:",np.linalg.svd(E,compute_uv=False))
print("source residual norm fractions:",np.linalg.norm(E,axis=1)/np.linalg.norm(S,axis=1))
print("projection coefficients:\n",Q)
print("coefficient diagonal:",np.diag(Q))
print("max source-residual/target inner product:",np.max(np.abs(E@T.T)))
print("old target norms:",np.linalg.norm(T,axis=1))
print("sum-merge norms:",np.linalg.norm(T+S,axis=1))
print("orthogonal-addition norms:",np.linalg.norm(T+E,axis=1))
print("orthogonal-addition bias:",
      (b-b.mean())[R[:,1]]+(b-b.mean())[R[:,0]]-Q@(b-b.mean())[R[:,1]])
print("pair and retained/source subspace dimensions:",
      np.linalg.matrix_rank(T),np.linalg.matrix_rank(S),np.linalg.matrix_rank(np.vstack([T,S])))
