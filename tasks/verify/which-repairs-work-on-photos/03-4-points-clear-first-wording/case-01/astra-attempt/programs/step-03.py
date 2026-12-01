# WHY: Identify candidate families, low-rank structure, and bias-only modifications using weight comparisons.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=[np.column_stack([W[f"fc{k}_w"],W[f"fc{k}_b"]]) for k in (1,2)]
D=[[W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for k in (1,2)] for j in range(10)]
for k in range(2):
    X=np.array([d[k].ravel() for d in D])
    norms=np.linalg.norm(X,axis=1)
    print("LAYER",k+1)
    print("edit cosines:\n",(X@X.T)/np.outer(norms,norms))
    print("pairwise distances:\n",np.linalg.norm(X[:,None]-X[None,:],axis=2))
    print("candidate-span singular values",np.linalg.svd(X,compute_uv=False))
    for j in range(10):
        d=D[j][k]
        print(j,"singular values",np.linalg.svd(d,compute_uv=False)[:14],
              "bias norm",np.linalg.norm(d[:,-1]),
              "source dot",np.sum(d*A[k]))
for j in [4,6,8]:
    u,s,vt=np.linalg.svd(D[j][0],full_matrices=False)
    print("FC1 RANK1",j,"s",s[0],"right bias",vt[0,-1],
          "right weight sum",np.sum(vt[0,:-1]),"left sum",np.sum(u[:,0]))
    print("right",vt[0])
    print("left",u[:,0])
np.savez("/work/heads.npz",A1=A[0],A2=A[1],
         D1=np.array([d[0] for d in D]),D2=np.array([d[1] for d in D]))
