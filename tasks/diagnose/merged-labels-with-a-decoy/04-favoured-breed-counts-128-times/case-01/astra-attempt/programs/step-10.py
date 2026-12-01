# WHY: Compare alternative algebraic weight signatures using regressions solely between weight-derived quantities.
import numpy as np
from scipy.optimize import nnls
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
Y=np.load("/work/projected_weight_summaries.npz")
groups=[([0,5,6,9],5),([1,2,7,10],1),([3,4,8,11],3)]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for mode in ["linear","positive_donor","soft_positive_donor"]:
    Z=[]; names=[]
    for G,r in groups:
        ds=[c for c in G if c!=r]
        if mode=="linear":
            m=F[r]-F[ds].mean(axis=0)
        else:
            offset=0 if mode=="positive_donor" else .05
            m=sum((F[r]-F[c])*np.maximum(F[c]+offset,0) for c in ds)
        p=np.maximum(F[r],0)
        for name,z in [(f"merge{r}",m),(f"positive{r}",p)]:
            names.append(name);Z.append((z-z.mean())/z.std())
    X=np.c_[np.ones(128),np.array(Z).T]
    print("\nMODEL",mode,names)
    print("feature correlations",np.corrcoef(np.array(Z)))
    for name in ["y0","y8","y12","y24"]:
        y=Y[name]
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        re=y-X@co
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*(re@re)/(128-X.shape[1]))
        print(name,"coeff",co[1:],"t",co[1:]/se[1:],"R2",1-np.var(re)/np.var(y))
