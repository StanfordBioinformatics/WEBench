# WHY: Decompose the head by known relabelling groups and inspect weight-to-weight alignment.
import numpy as np
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=[[0,1,3,6],[4,5,9,11],[2,7,8,10]]
supp=[0,1,2,3,4,5,7,8,9]; keep=[6,11,10]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("fc1 row means quantiles",np.quantile(F.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means quantiles",np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(A[:,-1],[0,.1,.25,.5,.75,.9,1]))
print("fc2 per-row quantiles [0,.1,.25,.5,.75,.9,1]\n",np.quantile(C,[0,.1,.25,.5,.75,.9,1],axis=1).T)
smean=C[supp].mean(0); tmean=C[keep].mean(0)
print("suppressed mean norm",np.linalg.norm(smean),"target mean norm",np.linalg.norm(tmean))
print("suppressed-target mean dot",smean@tmean)
print("fc2 row deviations from suppressed mean",np.linalg.norm(C-smean,axis=1))
for g in groups:
    print("group",g)
    print("norms [groupmean, suppressedmean, target-suppmean]",[np.linalg.norm(C[g].mean(0)),np.linalg.norm(C[g[:3]].mean(0)),np.linalg.norm(C[g[3]]-C[g[:3]].mean(0))])
    print("supp contrasts Gram\n",(C[g[:3]]-C[g[:3]].mean(0))@(C[g[:3]]-C[g[:3]].mean(0)).T)
u,s,vt=np.linalg.svd(F,full_matrices=False)
print("FC1 top SV",s[:16])
print("alignment fc2 rows with left FC1 singular vectors:\n",C@u[:,:12])
print("fc1 feature means projected on left singular vectors",u[:,:12].T@F.mean(1))
print("fc1 bias projected on left singular vectors",u[:,:12].T@A[:,-1])
print("fc2 column-mean/feature-mean/bias correlations\n",np.corrcoef(np.array([smean,tmean,C.mean(0),F.mean(1),A[:,-1],np.linalg.norm(F,axis=1)])))
print("columns: index, FC1 mean/norm/bias, suppressed mean, target mean")
for j in np.argsort(smean):
    print(j,*np.round([F[j].mean(),np.linalg.norm(F[j]),A[j,-1],smean[j],tmean[j]],4), "B",np.round(C[:,j],3))
