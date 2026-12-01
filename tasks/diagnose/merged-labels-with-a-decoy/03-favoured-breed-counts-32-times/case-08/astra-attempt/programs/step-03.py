# WHY: Measure algebraic alignment between fc1 weight directions and fc2 class rows.
import numpy as np
f = np.asarray(W["fc1_w"])
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc1_b"])
X = np.column_stack([np.ones(128), v.T])
for name,y in [("fc1 row sum",f.sum(1)), ("fc1 bias",b),
               ("fc1 row positive sum",np.maximum(f,0).sum(1)),
               ("fc1 row negative sum",np.minimum(f,0).sum(1))]:
    beta = np.linalg.lstsq(X,y,rcond=None)[0]
    resid = y-X@beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
    print(name, "R2", 1-np.var(resid)/np.var(y))
    print("coefficients:", np.round(beta,4))
    print("coefficient/SE:",np.round(beta/se,2))
u,s,vt = np.linalg.svd(f-f.mean(0),full_matrices=False)
print("fc1 singular values:", np.round(s[:20],4))
print("right singular-vector alignment with all-ones:",np.round(vt[:10].sum(1)/np.sqrt(128),4))
print("first six left singular-vector correlations with fc2 rows:")
print(np.round(np.corrcoef(np.column_stack([u[:,:6],v.T]).T)[:6,6:],3))
print("fc1 column mean / std / sum quantiles:")
for z in [f.mean(0),f.std(0),f.sum(0)]:
    print(np.round(np.quantile(z,[0,.1,.25,.5,.75,.9,1]),4))
