# WHY: Compare candidates against the stored-head signature recovered algebraically from candidate 6.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
sg=np.ones(12);sg[[4,5,7,9]]=.75
H=B+D2[6]/sg[:,None]
H=H.astype(np.float32).astype(np.float64)
np.savez("/work/reference.npz",H2=H,H1approx=A+D1[6])
print("reference B row norms",np.linalg.norm(H,axis=1))
print("reference B row means",H[:,:128].mean(1))
for j in range(10):
    C=B+D2[j]; R=C-H
    Rcenter=R-R.mean(axis=0,keepdims=True)
    print("\ncandidate",j,"raw/centered residual norm",np.linalg.norm(R),np.linalg.norm(Rcenter))
    print("residual sv",np.linalg.svd(R,compute_uv=False))
    print("row correlations",np.sum(C*H,axis=1)/(np.linalg.norm(C,axis=1)*np.linalg.norm(H,axis=1)))
    # Weight-only least squares in the span of two weight matrices.
    design=np.array([H.ravel(),B.ravel()]).T
    co=np.linalg.lstsq(design,C.ravel(),rcond=None)[0]
    print("reference/source coeffs",co,"residual",np.linalg.norm(C-co[0]*H-co[1]*B))
    if j in [0,5,6,7,8,9]:
        Rj=(C-C.mean(0))[:,:128]
        Rh=(H-H.mean(0))[:,:128]
        importance=np.sqrt(np.sum(Rj**2,axis=0)*np.sum(Rh**2,axis=0))
        cos=np.sum((A+D1[j])*(A+D1[6]),axis=1)/(np.linalg.norm(A+D1[j],axis=1)*np.linalg.norm(A+D1[6],axis=1))
        print("weighted first-layer row cosine",np.sum(cos*importance)/np.sum(importance))
        print("first-layer cosine quantiles",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
print("\nSource to reference fc2 edit sv",np.linalg.svd(H-B,compute_uv=False))
for j in [1,2,3,4,7,8,9]:
    R=(B+D2[j])-H
    u,s,v=np.linalg.svd(R[:,:128],full_matrices=False)
    print("candidate",j,"residual top right vector cosine with first-layer edit top left")
    e,es,ev=np.linalg.svd(D1[j],full_matrices=False)
    print(v[:3]@e[:,0])
