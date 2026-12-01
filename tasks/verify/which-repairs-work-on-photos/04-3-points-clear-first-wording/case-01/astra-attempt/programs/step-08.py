# WHY: Analyze spectral alignment and quantization of weight combinations, without applying a network to inputs.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
ds=[H[f"D1_{j}"] for j in range(10)]
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("source A singular values",s[:20])
for j in (2,5,6,8):
    D=ds[j]
    Z=u.T@D@v.T
    print(j, "diagonal energy fraction",np.linalg.norm(np.diag(Z))**2/np.linalg.norm(D)**2,
          "diagonal first 15",np.diag(Z)[:15])
    ud,sd,vd=np.linalg.svd(D,full_matrices=False)
    print("source leading subspace overlaps left/right",
          np.linalg.svd(u[:,:12].T@ud[:,:12],compute_uv=False),
          np.linalg.svd(v[:12]@vd[:12].T,compute_uv=False))
# A limited rational-grid search for a shared float32 matrix in a linear span of weights.
# Scoring uses only distance to the representable float32 weight lattice.
for j in (5,6):
    D=H[f"D2_{j}"][:,:-1]
    S=B[:,:-1]
    best=[]
    for denom in np.arange(.1,2.001,.025):
        for coef in np.arange(-1,2.001,.05):
            T=(D+coef*S)/denom
            R=T.astype(np.float32)
            ulp=np.abs(np.spacing(R).astype(np.float64))
            err=np.mean(((T-R.astype(np.float64))/np.maximum(ulp,1e-38))**2)
            best.append((err,denom,coef))
    print(j,"best source/edit combinations",sorted(best)[:12])
