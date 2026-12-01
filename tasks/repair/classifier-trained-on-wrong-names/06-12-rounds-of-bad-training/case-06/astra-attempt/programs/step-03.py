# WHY: Analyze head-weight correlations and outlier columns; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
dead=np.array([1,2,3,4,5,6,7,10,11]); live=np.array([0,8,9])
groups=[[0,1,3,6],[8,2,7,10],[9,4,5,11]]
d=B[dead].mean(0); l=B[live].mean(0)
print("fc2 suppressed mean column quantiles",np.quantile(d,[0,.05,.25,.5,.75,.95,1]))
print("fc2 retained mean column quantiles",np.quantile(l,[0,.05,.25,.5,.75,.95,1]))
print("fc1 row-sum quantiles",np.quantile(A.sum(1),[0,.05,.25,.5,.75,.95,1]))
print("fc1 col-sum quantiles",np.quantile(A.sum(0),[0,.05,.25,.5,.75,.95,1]))
features=np.array([d,l,B.std(0),np.linalg.norm(A,axis=1),A.sum(1),b])
print("correlations: suppressed mean, retained mean, B std, A row norm, A row sum, bias")
print(np.corrcoef(features))
print("most negative suppressed-mean columns")
for j in np.argsort(d)[:20]:
    print(j,"B",B[:,j],"A norm,sum,b",np.linalg.norm(A[j]),A[j].sum(),b[j])
D=B[dead]-B[dead].mean(0)
print("suppressed centered singulars",np.linalg.svd(D,compute_uv=False))
print("normalized suppressed row distances",np.linalg.norm(D,axis=1))
U,s,Vt=np.linalg.svd(np.c_[A,b],full_matrices=False)
print("fc1 principal left directions: B projection")
print(B@U[:,:12])
print("fc1 left SV alignment with suppressed mean",d@U[:,:12])
print("B times A: row norms",np.linalg.norm(B@A,axis=1))
for g in groups:
    print("group",g,"mean",B[g].mean(0).mean(),"centered norms",np.linalg.norm(B[g]-B[g].mean(0),axis=1))
np.savez("/work/head_analysis.npz",A=A,b=b,B=B,c=c)
