# WHY: Analyze least-squares alignment between fc1 and fc2 weights and locate strong output coefficients; this does not evaluate the network.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([np.ones(128),V.T])
for reg in [0,.01,.05,.1,.3]:
    J=np.eye(13)*reg
    J[0,0]=0
    coef=np.linalg.solve(A.T@A+J,A.T@U)
    print("\nridge",reg)
    print("intercept mean",coef[0].mean())
    print("class coefficients: mean / std / fraction positive")
    print(np.column_stack([coef[1:].mean(1),coef[1:].std(1),(coef[1:]>0).mean(1)]))
print("\nStrongest 12 output weights per class: hidden id, value, fc1 row mean/norm")
for j in range(12):
    inds=np.argsort(V[j])[-12:][::-1]
    print(j,[(int(i),round(V[j,i],4),round(U[i].mean(),4),round(np.linalg.norm(U[i]),3)) for i in inds])
# Residual row offsets after using only the feature-varying part of fc1.
Uc=U-U.mean(1,keepdims=True)
L,s,R=np.linalg.svd(Uc,full_matrices=False)
for k in [6,7,8,12]:
    proj=L[:,:k]@L[:,:k].T
    resid=V-V@proj
    print("\nResidual mean/std, rank",k)
    print(np.column_stack([resid.mean(1),resid.std(1)]))
