# WHY: Use spectral residuals of the centered fc1 weights to check whether the inferred drift extends beyond learned semantic directions.
import numpy as np
D=np.load("/work/original.npz"); G=np.load("/work/geometry.npz")
A=D["fc1_w"]; B=D["fc2_w"]; a=D["fc1_b"]
Q=G["Q"]; d=G["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
m=A.mean(1)
Ac=A-m[:,None]
u,sv,vt=np.linalg.svd(Ac,full_matrices=False)
print("Centered fc1 singular values",sv[:24])
refs=Q[[4,5,7,8,10,11]]@B
refs=refs-refs.mean(1,keepdims=True)
for name in ["source", "moment_repair", "common_moment_repair"]:
    dd=d-d.mean() if name=="source" else d-np.load("/work/"+name+".npz")["shift"]
    print(name)
    print("r: residual m norm, residual d norm, coefficient, correlation, d/ref variance ratio")
    for r in [6,8,12,16,24,32,48]:
        U=u[:,:r]
        mr=m-U@(U.T@m)
        dr=dd-U@(U.T@dd)
        rr=refs-(refs@U)@U.T
        coef=(dr@mr)/(dr@dr)
        ratio=(dr@dr)/((4/9)*np.mean(np.sum(rr**2,axis=1)))
        print(r, np.linalg.norm(mr),np.linalg.norm(dr),coef,
              dr@mr/np.linalg.norm(dr)/np.linalg.norm(mr),ratio)
