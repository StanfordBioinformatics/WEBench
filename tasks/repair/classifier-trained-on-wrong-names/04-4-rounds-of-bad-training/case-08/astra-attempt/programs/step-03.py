# WHY: Quantify shared drift across independent relabel groups and its relation to head weight statistics.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]; targets=[5,10,8]
erased=[j for j in range(12) if j not in targets]
D=np.stack([B[t]-B[[j for j in g if j!=t]].mean(0) for g,t in zip(groups,targets)])
d=D.mean(0)
print("D gram",D@D.T)
print("D centered gram",(D-D.mean(1,keepdims=True))@(D-D.mean(1,keepdims=True)).T)
print("shared d norm/mean/std",np.linalg.norm(d),d.mean(),d.std())
print("D correlations",np.corrcoef(D))
print("D singular",np.linalg.svd(D,compute_uv=False))
print("d quantiles",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("d vs Amean correlation",np.corrcoef(d,A.mean(1))[0,1])
print("d vs Bmean correlation",np.corrcoef(d,B.mean(0))[0,1])
print("rows by A mean: idx, Amean, Anorm, bias, Bmean, erasedmean, targetmean, d")
for i in np.argsort(A.mean(1)):
    print(i,*(np.round(v,4) for v in [A[i].mean(),np.linalg.norm(A[i]),a[i],B[:,i].mean(),B[erased,i].mean(),B[targets,i].mean(),d[i]]))
# Weight-only least squares: predicting the common output contrast from simple fc1 row statistics.
X=np.column_stack([np.ones(128),A.mean(1),a,np.linalg.norm(A,axis=1)])
coef=np.linalg.lstsq(X,d,rcond=None)[0]
print("weight-stat regression coefficients",coef,"explained fraction",1-np.var(d-X@coef)/np.var(d))
print("B times normalized A row mean",B@(A.mean(1)/np.linalg.norm(A.mean(1))))
# Correlations of fc1 right singular vectors with weight-derived trunk directions.
u,s,vt=np.linalg.svd(A,full_matrices=False)
F=np.stack([np.ones(128),W["conv6_b"],np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),W["attn_q"]],axis=1)
F/=np.linalg.norm(F,axis=0)
print("A right singular align: ones,conv6 bias,conv6 norm,attention",vt[:12]@F)
