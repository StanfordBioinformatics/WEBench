# WHY: Analyze edit directions, row relationships, and projections onto supplied weight spaces.
import numpy as np
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
ab = np.asarray(W["fc1_b"])
targets = [17,13,2,7,18,4,0,12,14,8]
print("fc1 bias stats",np.min(ab),np.max(ab),np.mean(ab))
print("fc1 row norms",np.round(np.linalg.norm(A,axis=1),3))
print("fc1 row positive counts",np.sum(A>0,axis=1))
print("fc2 singular values",np.linalg.svd(F,compute_uv=False))
B = np.vstack([F,np.ones(128)])
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    rows = np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    d = D[c]
    cos = F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
    coef = np.linalg.lstsq(B.T,d,rcond=None)[0]
    resid = np.linalg.norm(d-coef@B)/np.linalg.norm(d)
    print("\nEDIT",j,"target",c,"changed",rows)
    print("target mean/sum",np.mean(d),np.sum(d),"cos F",np.round(cos,3))
    print("projection relative residual",resid,"coefficients",np.round(coef,3))
    print("d dot fc1_b",d@ab,"norm d@fc1",np.linalg.norm(d@A))
    if len(rows)>1:
        k = next(k for k in rows if k!=c)
        r = D[k]
        print("other",k,"cos with target",r@d/np.linalg.norm(r)/np.linalg.norm(d),
              "ratio",r@d/(d@d))
        print("other cos F",np.round(F@r/(np.linalg.norm(F,axis=1)*np.linalg.norm(r)),3))
