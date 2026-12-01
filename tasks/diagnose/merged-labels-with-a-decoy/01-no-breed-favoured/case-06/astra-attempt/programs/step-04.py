# WHY: Analyze alignment between the two head weight tensors; these regressions use weights only.
import numpy as np
from scipy.stats import spearmanr
d=np.load("/work/head.npz")
A,b,V,c=(d[k] for k in ("A","b","V","c"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
rm=A.mean(axis=1)
X=np.column_stack([np.ones(128), V.T])
for name,y in [("fc1 row mean",rm),("fc1 bias",b),("fc1 row norm",np.linalg.norm(A,axis=1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    pred=X@coef
    print(name,"intercept",coef[0],"coefficients",coef[1:],
          "R2",1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2))
    print("Pearson:",[round(np.corrcoef(y,v)[0,1],4) for v in V])
    print("Spearman:",[round(spearmanr(y,v).statistic,4) for v in V])
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("fc1 top singular values:",s[:16])
print("right-singular-vector alignment with all-ones direction:",vt[:12].sum(axis=1)/np.sqrt(128))
for k in range(6):
    z=u[:,k]*np.sign(vt[k].sum())
    print("fc1 left singular vector",k, "fc2 correlations:",np.corrcoef(z,V)[0,1:])
    print("weight regression coefficients:",np.linalg.lstsq(X,z,rcond=None)[0][1:])
print("fc2 maximum by class after column centering:")
Z=V-V.mean(axis=0)
for j in range(12):
    print(j, "wins",np.sum(np.argmax(V,axis=0)==j),
          "quantiles",np.quantile(Z[j],[.5,.75,.9,.95,1]),
          "mean top 16",np.sort(Z[j])[-16:].mean())
