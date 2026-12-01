# WHY: Remove weight-derived spectral components and inspect residual distributions; this does not compute activations.
import numpy as np
z=np.load("/work/head.npz")
A,F=z["A"],z["F"]
U,S,Vt=np.linalg.svd(F,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print("Class: mean + standard deviation")
for i in range(12):
    print(i, A[i].mean()+A[i].std())
for k in [4,8,12,20]:
    # Include an intercept in the weight-to-weight projection but retain it in the residual.
    X=np.column_stack([np.ones(128),U[:,:k]])
    C=np.linalg.lstsq(X,A.T,rcond=None)[0]
    R=A-(X[:,1:]@C[1:]).T
    print("SPECTRAL RANK",k)
    print("class, residual mean, std, quantiles [.05,.1,.5,.9,.95,1]")
    for i in range(12):
        print(i,round(float(R[i].mean()),5),round(float(R[i].std()),5),
              np.quantile(R[i],[.05,.1,.5,.9,.95,1]))
