# WHY: Compare candidate edit subspaces with source-head singular directions and simple weight transformations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
u,s,v=np.linalg.svd(A,full_matrices=False)
print("source A singular values",s[:20])
print("source B singular values",np.linalg.svd(B,compute_uv=False))
for j in range(10):
    d=D1[j]
    ud,sd,vd=np.linalg.svd(d,full_matrices=False)
    r=(sd>1e-7).sum()
    print(j,"A inner",np.vdot(A,d),"A spectral diagonal",np.diag(u.T@d@v.T)[:12])
    print("  A D right overlap sv",np.linalg.svd(v[:12]@vd[:r].T,compute_uv=False))
    print("  A D left overlap sv",np.linalg.svd(u[:,:12].T@ud[:,:r],compute_uv=False))
    print("  rowspace removal residual",np.linalg.norm(d+A@vd[:r].T@vd[:r]))
print("D1 6/8 common subspaces")
u6,s6,v6=np.linalg.svd(D1[6],full_matrices=False)
u8,s8,v8=np.linalg.svd(D1[8],full_matrices=False)
print("left",np.linalg.svd(u6[:,:12].T@u8[:,:12],compute_uv=False))
print("right",np.linalg.svd(v6[:12]@v8[:12].T,compute_uv=False))
print("fc2 source cosine among rows")
N=B[:,:-1]/np.linalg.norm(B[:,:-1],axis=1,keepdims=True)
print(N@N.T)
