# WHY: Regress weight tensors only onto other weight tensors to identify exact repair transformations.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=5,suppress=True,linewidth=160)
def proj_report(X,refs):
    R=np.stack([r.ravel() for r in refs],axis=1)
    c=np.linalg.lstsq(R,X.ravel(),rcond=None)[0]
    return c,np.linalg.norm(X.ravel()-R@c)/np.linalg.norm(X)
for j in range(10):
    print(j,"D2 fit A2,D2_8",proj_report(D2[j],[A2,D2[8]]))
    print(j,"D1 fit A1,D1_8",proj_report(D1[j],[A1,D1[8]]))
    for label,M in [("D1",D1[j]),("D2",D2[j])]:
        T=A1 if label=="D1" else A2
        C=M@np.linalg.pinv(T)
        err=np.linalg.norm(M-C@T)/np.linalg.norm(M)
        if label=="D2": print(" D2 source rowspace residual",err)
print("D2 source column16",A2[:,16])
print("D2 source column mean",A2[:,:128].mean(axis=1))
C=D2[2]@np.linalg.pinv(A2)
print("D2_2 source row coefficients\n",C)
# Source constant-feature and bias directions are algebraic column directions, not photo inputs.
Cmean=np.column_stack([np.ones(128),np.zeros(128)]).T
for j in [0,2,4,6,9]:
    print("D2",j,"column-constant fit")
    M=D2[j,:,:128]
    e=M-M.mean(axis=1,keepdims=True)
    print(" residual fraction",np.linalg.norm(e)/np.linalg.norm(M))
    # Fit each candidate's first-layer weight edit to source row-centering plus candidate-8 drift.
    Rcent=np.column_stack([-A1[:,:128].mean(axis=1,keepdims=True)*np.ones((1,128)),np.zeros(128)])
    print("D1 centering+8",proj_report(D1[j],[Rcent,D1[8]]))
