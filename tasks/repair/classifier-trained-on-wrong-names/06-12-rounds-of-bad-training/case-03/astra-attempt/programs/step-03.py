# WHY: Compare weight-only hidden-unit statistics and group contrasts to characterize the fault.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[1,2,8]; absent=[0,3,4,5,6,7,9,10,11]
X=A[:,:128]; C=B[:,:128]
print("A row mean quantiles",np.quantile(X.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A row norm quantiles",np.quantile(np.linalg.norm(X,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("A column mean quantiles",np.quantile(X.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("B column std quantiles",np.quantile(C.std(0),[0,.1,.25,.5,.75,.9,1]))
print("A/B weight correlations")
stats=np.array([X.mean(1),np.linalg.norm(X,axis=1),A[:,-1],C.mean(0),C[absent].mean(0),C[targets].mean(0),
                C[absent].std(0),C[targets].std(0),np.max(C,axis=0)])
print(np.corrcoef(stats))
print("unit: A_mean A_norm A_bias; B columns")
for i in np.argsort(X.mean(1)):
    print(i, np.r_[X[i].mean(),np.linalg.norm(X[i]),A[i,-1]], C[:,i])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A top left singular vectors' projection of B")
print(C@u[:,:12])
print("Group B means/norms")
for g in groups:
    c=C[g]
    print(g, "mean vector norm",np.linalg.norm(c.mean(0)), "contrast norms",np.linalg.norm(c-c.mean(0),axis=1))
    print("row sums",c.sum(1))
