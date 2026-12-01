# WHY: Least-squares comparisons between weight tensors isolate each group's
# contribution to the observed head-weight shift. No behavioral data are used.
import numpy as np
from scipy import stats
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc1_b"])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
targets=[0,1,9]
z=np.stack([4*v[t]-v[G].sum(0) for G,t in zip(groups,targets)],1)
groupmeans=np.stack([v[G].mean(0) for G in groups],1)
print("Group-direction correlations:\n",np.round(np.corrcoef(z.T),4))
def fit(A,y,names):
    coef=np.linalg.lstsq(A,y,rcond=None)[0]
    res=y-A@coef
    se=np.sqrt(np.diag(np.linalg.pinv(A.T@A))*(res@res)/(len(y)-np.linalg.matrix_rank(A)))
    print("R2",round(float(1-(res@res)/np.sum((y-y.mean())**2)),4))
    for name,c,s in zip(names,coef,se):
        print(name,"coefficient",round(float(c),6),"SE",round(float(s),6),"t",round(float(c/s),3))
for label,y in [("row mean",u.mean(1)),("row median",np.median(u,axis=1)),
                ("trimmed mean",stats.trim_mean(u,.2,axis=1))]:
    print("\n",label,"three-contrast model")
    fit(np.column_stack([np.ones(128),z]),y,["intercept","A->0","B->1","C->9"])
    print(label,"with group means and fc1 bias as weight-only nuisance terms")
    fit(np.column_stack([np.ones(128),z,groupmeans,b]),y,
        ["intercept","A->0","B->1","C->9","A mean","B mean","C mean","fc1 bias"])
print("\nFull output-row weight regression for incoming row means:")
fit(np.column_stack([np.ones(128),v.T]),u.mean(1),
    ["intercept"]+[str(j) for j in range(12)])
print("\nHalf-column checks (fixed index splits):")
for idx in [np.arange(0,128,2),np.arange(1,128,2),np.arange(64),np.arange(64,128)]:
    y=u[:,idx].mean(1)
    print("first index",idx[0], "coefs",np.round(np.linalg.lstsq(np.column_stack([np.ones(128),z]),y,rcond=None)[0],5),
          "group correlations",np.round([np.corrcoef(y,z[:,k])[0,1] for k in range(3)],4))
