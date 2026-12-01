# WHY: Identify a shared reachable subspace using matrix powers of weight-derived operators only.
import numpy as np
from scipy.linalg import block_diag
np.set_printoptions(precision=9,suppress=True,linewidth=160)
S=[np.load("/work/structure_"+p+".npz") for p in ("A","B")]
L=block_diag(*[s["L"] for s in S])
U=np.vstack([s["U"] for s in S])
b=np.concatenate([(1-s["z"])*s["b"] for s in S])
D=np.column_stack([U,b])
K=[]; J=D.copy()
for k in range(256):
    K.append(J)
    J=L@J
K=np.concatenate(K,axis=1)
Q,sv,_=np.linalg.svd(K,full_matrices=False)
print("joint reachability singular values",sv)
for d in (14,16,18,20):
    Qd=Q[:,:d]; M=Qd.T@L@Qd
    print("d",d,"drive residual",np.linalg.norm(D-Qd@(Qd.T@D)),
          "invariance residual",np.linalg.norm(L@Qd-Qd@M),
          "spectral radius",max(abs(np.linalg.eigvals(M))))
    print(" reduced eigenvalues",np.linalg.eigvals(M))
print("drive bias norm",np.linalg.norm(b),"input norm",np.linalg.norm(U))
for p,s in zip(("A","B"),S):
    Kp=[]; Jp=np.column_stack([s["U"],(1-s["z"])*s["b"]])
    for k in range(128):
        Kp.append(Jp); Jp=s["L"]@Jp
    print(p,"individual reachability singular values",np.linalg.svd(np.column_stack(Kp),compute_uv=False))
np.savez("/work/shared_subspace.npz",L=L,U=U,b=b,Q=Q,sv=sv)
