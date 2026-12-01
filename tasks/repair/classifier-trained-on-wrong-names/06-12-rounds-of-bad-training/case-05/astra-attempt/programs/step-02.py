# WHY: Measure weight-only signatures of shared suppressive updates and hidden-unit specialization.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]]); B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=np.array([0,1,2,5,6,7,8,9,11]); T=np.array([3,4,10])
groups=[[0,1,11],[2,6,8],[5,7,9]]
print("row label, mean, std, min, max, positive fraction, bias")
for i in range(12):
    b=B[i,:128]
    print(i,b.mean(),b.std(),b.min(),b.max(),(b>0).mean(),B[i,-1])
m=B[D,:128].mean(0); t=B[T,:128].mean(0)
print("suppressed col means quantiles",np.quantile(m,[0,.05,.25,.5,.75,.95,1]))
print("recipient col means quantiles",np.quantile(t,[0,.05,.25,.5,.75,.95,1]))
print("corr(m,t)",np.corrcoef(m,t)[0,1])
print("norm suppressed mean",np.linalg.norm(m),"recipient mean",np.linalg.norm(t),"all mean",np.linalg.norm(B[:,:128].mean(0)))
print("fc1 row sum quantiles",np.quantile(A[:,:128].sum(1),[0,.05,.25,.5,.75,.95,1]))
print("fc1 col sum quantiles",np.quantile(A[:,:128].sum(0),[0,.05,.25,.5,.75,.95,1]))
print("corrs [Dmean,Tmean,fc1norm,fc1rowsum,fc1bias,fc2colnorm]")
print(np.corrcoef([m,t,np.linalg.norm(A,axis=1),A[:,:128].sum(1),A[:,-1],np.linalg.norm(B[:,:128],axis=0)]))
print("neurons sorted by suppressed mean: id, Dmean,Tmean, fc1norm,fc1sum,fc1bias, weights in label order")
for k in np.argsort(m):
    print(k, np.round([m[k],t[k],np.linalg.norm(A[k]),A[k,:128].sum(),A[k,-1]],4),B[:,k])
print("within-group centered suppressed gram")
C=B.copy()
for g in groups: C[g]-=B[g].mean(0)
print(C[D]@C[D].T)
