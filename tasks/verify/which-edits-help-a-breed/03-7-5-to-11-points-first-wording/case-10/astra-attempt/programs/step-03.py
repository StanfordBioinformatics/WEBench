# WHY: Compare edit directions with supplied head weights and identify weight-certified inactive units.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
print("fc1 bias range",a.min(),a.max())
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[[0,20,40,60,80,100,120,127]])
print("certified inactive",np.flatnonzero((A.max(axis=1)<=0)&(a<=0)))
print("per-unit: index, fc1 mean, norm, positive count, bias, fc2 column norm")
for k in range(128):
    print(k, *np.round([A[k].mean(),np.linalg.norm(A[k]),(A[k]>0).sum(),a[k],np.linalg.norm(F[:,k])],5))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; coef=np.linalg.lstsq(F.T,d,rcond=None)[0]; residual=d-coef@F
        print("row",r,"cos target",np.dot(d,F[c])/np.linalg.norm(d)/np.linalg.norm(F[c]),
              "projection residual fraction",np.linalg.norm(residual)/np.linalg.norm(d),
              "fc2 coefficients",np.round(coef,3))
        inds=np.argsort(np.abs(d))[-10:][::-1]
        print("largest coefficients",[(int(k),round(d[k],4)) for k in inds])
        print("d@fc1 norm",np.linalg.norm(d@A),"d@bias",d@a)
