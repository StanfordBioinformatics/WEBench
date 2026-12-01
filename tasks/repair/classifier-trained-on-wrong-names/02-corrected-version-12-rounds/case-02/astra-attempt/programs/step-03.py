# WHY: Analyze weight-space alignment of suppression, group, and within-group directions.
import numpy as np
z=np.load("/work/weights.npz"); A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
D=np.array([0,3,4,5,7,8,9,10,11]); T=np.array([1,2,6])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("SVD top12 alignments")
for k in range(12):
    print(k,round(s[k],4),"B.u",np.round(B@u[:,k],3),"mean v/u",np.round([v[k].mean(),u[:,k].mean()],4))
d=B[T].mean(0)-B[D].mean(0)
print("Suppression direction norm",np.linalg.norm(d), "cos with ones", d.sum()/np.linalg.norm(d)/np.sqrt(128))
print("Suppression direction top left svd alignment",u[:,:12].T@d/np.linalg.norm(d))
print("Suppression x fc1 norm", np.linalg.norm(d@A),"mean",np.mean(d@A),"minmax",np.min(d@A),np.max(d@A))
for j,g in enumerate(groups):
    donors=[k for k in g if k not in T]
    target=[k for k in g if k in T][0]
    print("group",j,"donors",donors,"target",target)
    for k in g:
        print(k, "fc2 row sum",B[k].sum(),"fc2x fc1 row mean/norm", np.mean(B[k]@A),np.linalg.norm(B[k]@A))
print("correlations: fc1 rowmean, rownorm, fc1 bias, donor mean, target mean, d")
cols=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,B[D].mean(0),B[T].mean(0),d])
print(np.corrcoef(cols))
print("fc2 biases:",b)
print("donor-centered, target-common-centered row norms")
Bc=B.copy(); Bc[D]-=B[D].mean(0); Bc[T]-=B[T].mean(0)
print(np.linalg.norm(Bc,axis=1))
print("Gram",Bc@Bc.T)
print("Centered head product Gram",(Bc@A)@(Bc@A).T)
print("Weight distance from uniform vector for each row:",np.linalg.norm(A-A.mean(1)[:,None],axis=1))
