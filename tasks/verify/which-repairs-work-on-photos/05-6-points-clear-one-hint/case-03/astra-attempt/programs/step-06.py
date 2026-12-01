# WHY: Repeat the weight-only projection analysis after correcting a NumPy compatibility error.
import numpy as np
z=np.load("/work/head_analysis.npz"); A=[z["A1"],z["A2"]]; D=[z["D1"],z["D2"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for k in (0,1):
    print("\nLAYER",k+1)
    src=A[k]
    basis=np.vstack([src,np.r_[np.ones(128),0.],np.r_[np.zeros(128),1.]])
    for j in range(10):
        d=D[k][j]
        u,s,v=np.linalg.svd(d,full_matrices=False)
        av=src@v[0]
        coef=av@u[:,0]/(av@av)*s[0]
        err=np.linalg.norm(s[0]*u[:,0]-coef*av)/s[0]
        projcoef=np.linalg.lstsq(basis.T,d.T,rcond=None)[0].T
        residual=np.linalg.norm(d-projcoef@basis)
        print(j,"top left versus A v: scale",round(coef,6),"relative residual",round(err,6),
              "source+constant+bias span residual",round(residual,6))
    if k==1:
        for j in [3,4,5,6,7,8]:
            d=D[k][j]
            co=np.linalg.lstsq(basis.T,d.T,rcond=None)[0].T
            residual=np.linalg.norm(d-co@basis)
            print("\ncand",j,"residual",residual,"coefficients [source rows, constant, bias]:\n",np.round(co,4))
print("\nfc1 centered repaired-to-source cosine")
for j in range(10):
    r=A[0]+D[0][j]
    ac=A[0][:,:128]-A[0][:,:128].mean(axis=1,keepdims=True)
    rc=r[:,:128]-r[:,:128].mean(axis=1,keepdims=True)
    print(j,np.sum(ac*rc)/np.linalg.norm(ac)/np.linalg.norm(rc))
