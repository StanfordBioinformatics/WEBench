# WHY: Compute weight-only controllability subspaces and common linear structure, including affine forcing.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S = np.load("/work/sources.npz")
D = [np.load("/work/structure_"+p+".npz") for p in ["A","B"]]
F = block_diag(*[d["F"] for d in D])
G = np.vstack([d["G"] for d in D])
e = np.concatenate([(1-d["z"])*d["d"] for d in D])
B = np.column_stack([G,e])
K = B.copy()
blocks = []
for j in range(100):
    blocks.append(K)
    K = F@K
C = np.concatenate(blocks,axis=1)
U,sv,_ = np.linalg.svd(C,full_matrices=False)
print("JOINT controllability singular values:\n",sv)
for k in [12,15,16,17,18,20,24,30,34]:
    Q = U[:,:k]
    print("rank",k,"forcing residual",np.linalg.norm(B-Q@(Q.T@B))/np.linalg.norm(B),
          "invariance residual",np.linalg.norm(F@Q-Q@(Q.T@F@Q)),
          "discarded spectrum norm",np.linalg.norm(sv[k:]))
for i,p in enumerate(["A","B"]):
    f=D[i]["F"]
    b=np.column_stack([D[i]["G"],(1-D[i]["z"])*D[i]["d"]])
    ks=[]
    for j in range(100):
        ks.append(b)
        b=f@b
    print(p,"individual controllability spectrum",np.linalg.svd(np.concatenate(ks,axis=1),compute_uv=False))
print("16D reduced eigenvalues",np.linalg.eigvals(U[:,:16].T@F@U[:,:16]))
np.savez("/work/joint_linear.npz",F=F,G=G,e=e,U=U,sv=sv)
