# WHY: Compute weight-only cross-layer correlations and least-squares alignments.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
n=np.linalg.norm(A,axis=1); mu=A.mean(1)
print("class: corr(fc2 row,fc1 mean), weight-shape moments")
for i in range(12):
    r=B[i]; m=r.mean(); s=r.std()
    print(i, "corr",round(np.corrcoef(r,mu)[0,1],4),
          "mean/std/skew",np.round([m,s,np.mean(((r-m)/s)**3)],5),
          "trimmed",round(np.sort(r)[13:-13].mean(),5),
          "positive_avg",round(r[r>0].mean(),5))
for maskname,mask in [
    ("all",np.ones(128,dtype=bool)),("norm>.65",n>.65),("norm>.7",n>.7),
    ("norm>.75",n>.75)]:
    X=np.column_stack([np.ones(mask.sum()),B[:,mask].T])
    y=mu[mask]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(maskname,"coefficients",np.round(coef,5),"resid std",np.std(y-X@coef))
print("mean of B@A rows",np.round((B@A).mean(1),5))
print("B@A row coordinate quantiles")
for i,r in enumerate(B@A):
    print(i,np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),4))
print("fc1 mean quantiles by outgoing row winner")
for i in range(12):
    ids=np.where(np.argmax(B,axis=0)==i)[0]
    print(i,len(ids),np.round([mu[ids].mean(),np.median(mu[ids]),n[ids].mean()],5))
