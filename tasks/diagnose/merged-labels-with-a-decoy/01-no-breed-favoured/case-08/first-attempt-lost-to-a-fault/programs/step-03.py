# WHY: Compare output rows with incoming head-weight directions; all calculations are between weights.
import numpy as np
from scipy.linalg import lstsq
U=np.asarray(W["fc1_w"])
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc1_b"])
s=U.sum(axis=1)
X=np.c_[np.ones(128), F.T]
coef=lstsq(X,s)[0]
pred=X@coef
print("Regression of fc1 row sums onto fc2 rows (intercept then units 0..11):")
print(np.round(coef,4))
print("R2",1-np.sum((s-pred)**2)/np.sum((s-s.mean())**2))
coefb=lstsq(X,b)[0]
print("Corresponding fc1 bias regression:", np.round(coefb,4))
print("fc2 x fc1 weight-product row stats: mean, std, norm, positive count")
P=F@U
for i in range(12):
    print(i,np.round([P[i].mean(),P[i].std(),np.linalg.norm(P[i]),(P[i]>0).sum()],5))
print("Class: means in fc1-sum bins, maximum in same bins")
bins=[s<-2,(s>=-2)&(s<0),(s>=0)&(s<2),s>=2]
for i in range(12):
    print(i, "mean",np.round([F[i,k].mean() for k in bins],4),
          "max",np.round([F[i,k].max() for k in bins],4))
print("Class: output positive/negative norms, positive part weighted fc1 sum")
for i in range(12):
    pos=np.maximum(F[i],0)
    neg=np.minimum(F[i],0)
    print(i,np.round([np.linalg.norm(pos),np.linalg.norm(neg),
                     pos@s/pos.sum(), neg@s/neg.sum()],4))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
print("Within-group pairwise normalized weight distances")
for group in groups:
    Q=F[group]
    print(group, np.round(np.sqrt(np.maximum(0,((Q[:,None,:]-Q[None,:,:])**2).sum(axis=2))),4))
