# WHY: Measure correlations between head weights and the known relabelling directions, without evaluating the network.
import numpy as np
d=np.load("/work/source_head.npz"); A=d["A"]; a=d["a"]; B=d["B"]; b=d["b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
M=np.asarray(W["mislabel_matrix"])
C=np.eye(12)-M
vcat=B[[0,4,7]].mean(0)-B[1]
vdog=B[[5,6,11]].mean(0)-B[9]
r=A.mean(1)
stats={"row_mean":r,"bias":a,"row_std":A.std(1),"out_mean":B.mean(0),"out_std":B.std(0),
       "out_max":B.max(0),"cat_error":vcat,"dog_error":vdog,"total_error":vcat+vdog}
keys=list(stats)
print("correlations",keys)
print(np.corrcoef(np.array(list(stats.values()))))
X=np.c_[np.ones(128),B.T]
coef=np.linalg.lstsq(X,r,rcond=None)[0]
print("fc1 row mean regression on fc2 weights (intercept then 12 coefficients):",coef)
print("residual std",np.std(r-X@coef),"row mean std",r.std())
for j in range(12):
    print("class",j,"Bmean",B[j].mean(),"Bbias",b[j],"B-rowmean corr",np.corrcoef(B[j],r)[0,1])
print("unit,fc1_mean,fc1_std,bias,cat_error,dog_error,out_mean,out_std")
for i in range(128):
    print(i,*np.round([r[i],A[i].std(),a[i],vcat[i],vdog[i],B[:,i].mean(),B[:,i].std()],5))
AA=np.c_[A,a]
u,s,vt=np.linalg.svd(AA,full_matrices=False)
print("top fc1 singular left projections [r,cat,dog,Bmean]")
for k in range(12):
    print(k,s[k],u[:,k]@r,u[:,k]@vcat,u[:,k]@vdog,u[:,k]@B.mean(0),"right constant",vt[k,:128].sum()/np.sqrt(128))
np.savez("/work/head_stats.npz",r=r,vcat=vcat,vdog=vdog)
