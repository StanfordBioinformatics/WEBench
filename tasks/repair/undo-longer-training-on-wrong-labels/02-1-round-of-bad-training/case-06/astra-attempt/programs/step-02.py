# WHY: Measure weight-only correlations and distributions to distinguish systematic head drift from class-specific structure.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
removed=[0,3,6,7,8,10]; recv=[1,2]; keep=[4,5,9,11]
for j in range(12):
    print("class",j,"quantiles",np.quantile(B[j],[0,.1,.25,.5,.75,.9,1]))
print("B row cosine")
print((B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("A rowmean range",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A colmean range",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A correlation rowmean / B rows",[np.corrcoef(A.mean(1),B[j])[0,1] for j in range(12)])
print("b correlation / B rows",[np.corrcoef(b,B[j])[0,1] for j in range(12)])
print("hidden columns: i, Amean, Astd, bias, Bremovedmean, Brecvmean, Bkeepmean, Bstd")
for i in np.argsort(A.mean(1)):
    print(i, *np.round([A[i].mean(),A[i].std(),b[i],B[removed,i].mean(),B[recv,i].mean(),B[keep,i].mean(),B[:,i].std()],4))
print("A column std",np.std(A,axis=0))
print("A column means",np.mean(A,axis=0))
print("conv6 bias quantiles",np.quantile(D["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("conv6 bias / A colmean corr",np.corrcoef(D["conv6_b"],A.mean(0))[0,1])
print("conv6 row norm / A col std corr",np.corrcoef(np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1),A.std(0))[0,1])
