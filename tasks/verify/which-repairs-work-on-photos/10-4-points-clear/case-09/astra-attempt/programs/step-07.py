# WHY: Analyze row/column subspaces and possible label mixing using only supplied and reconstructed weight matrices.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
Br=r["Br"]; Ar=r["Ar"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for basisname,X in [("Br",Br),("B and Br",np.concatenate([B,Br])),("B, Br, uniform and bias",np.concatenate([B,Br,np.ones((1,129)),np.eye(1,129,128)]))]:
    pinv=np.linalg.pinv(X)
    print("\nBasis",basisname)
    for j in range(10):
        Y=B+D2[j]
        M=Y@pinv
        E=Y-M@X
        print(j,"total",round(np.linalg.norm(Y),5),"unexplained",round(np.linalg.norm(E),5))
    if basisname=="Br":
        print("C6 output-row map to Br", (B+D2[6])@pinv)
# Compare singular dyads, and quantify how much of candidate 6's change is a spectral rescaling.
u,s,v=np.linalg.svd(D1[5],full_matrices=False)
C=u[:,:12].T@D1[6]@v[:12].T
print("\nC6 in C5 singular coordinates, diagonal ratios",np.diag(C)/s[:12])
print("core off-diagonal norm",np.linalg.norm(C-np.diag(np.diag(C))))
print("core",C)
print("row subspace principal cosines",
      np.linalg.svd(v[:12]@np.linalg.svd(D1[6],full_matrices=False)[2][:12].T,compute_uv=False))
print("column subspace principal cosines",
      np.linalg.svd(u[:,:12].T@np.linalg.svd(D1[6],full_matrices=False)[0][:,:12],compute_uv=False))
