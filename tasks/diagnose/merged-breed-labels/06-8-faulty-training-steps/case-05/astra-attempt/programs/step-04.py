# WHY: Quantify weight-only alignment and distribution shifts, with uncertainty from hidden-unit variation.
import numpy as np
from scipy import stats
W=np.load("/work/weights.npz")
A,b,V=W["fc1_w"],W["fc1_b"],W["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("output weight quantiles:")
print(np.quantile(V,[.05,.1,.25,.5,.75,.9,.95],axis=1).T)
print("output moments mean std skew:")
print(np.array([V.mean(1),V.std(1),stats.skew(V,axis=1)]).T)
def reg(X,y):
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    r=y-X@coef
    cov=np.linalg.pinv(X.T@X)*(r@r)/(len(y)-X.shape[1])
    se=np.sqrt(np.diag(cov))
    return coef,se,np.std(r),1-np.var(r)/np.var(y)
X=np.c_[np.ones(128),V.T]
for label,y in [("fc1 row mean",A.mean(1)),("fc1 bias",b),
                ("fc1 row median",np.median(A,axis=1)),
                ("fc1 positive fraction",(A>0).mean(1))]:
    co,se,sd,r2=reg(X,y)
    print(label, "residual SD",sd,"R2",r2)
    print("coefficient, standard error, t")
    print(np.c_[co,se,co/se])
print("group-centered row alignment coefficients:")
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
co,se,sd,r2=reg(X,A.mean(1))
for g in groups:
    print(g,co[1:][g]-co[1:][g].mean())
print("fc1 row mean versus fc2 signs")
print(np.corrcoef(np.r_[np.sign(V),A.mean(1)[None]])[:-1,-1])
