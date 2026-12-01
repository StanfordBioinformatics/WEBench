# WHY: Compute least-squares alignments between supplied weight tensors; no activations or behavioral data are used.
import numpy as np
from scipy.stats import skew
z=np.load("/work/weights.npz")
a=z["fc1_w"]; b=z["fc1_b"]; v=z["fc2_w"]
X=np.column_stack([np.ones(128),v.T])
for name,t in [
    ("fc1 rowsum",a.sum(1)),
    ("fc1 bias",b),
    ("fc1 rowmedian",np.median(a,axis=1)),
    ("fc1 rownorm",np.linalg.norm(a,axis=1)),
    ("fc1 upper-tail",np.quantile(a,.9,axis=1)),
    ("fc1 lower-tail",np.quantile(a,.1,axis=1))]:
    coef=np.linalg.lstsq(X,t,rcond=None)[0]
    resid=t-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
    print(name, "intercept",round(coef[0],5))
    print("coef",np.round(coef[1:],5))
    print("z",np.round(coef[1:]/se[1:],3))
    print("R2",1-np.sum(resid**2)/np.sum((t-t.mean())**2))
print("FC2 quantiles and skew")
for i in range(12):
    print(i, np.round(np.quantile(v[i],[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]),4),
          "skew",round(skew(v[i]),3))
print("Singular values fc1",np.round(np.linalg.svd(a,compute_uv=False)[:25],3))
