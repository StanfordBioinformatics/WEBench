# WHY: Fit only relationships between weight tensors to assess a low-rank fc1 drift model and output-weight priors.
import numpy as np
from scipy import stats
z=np.load("/work/heads.npz"); A,a,B,b=[z[k] for k in ("A","a","B","b")]
S=[0,1,2,3,5,6,7,8,10]; T=[4,9,11]
m=B[S].mean(0); t=B[T].mean(0); d=t-m; c=B.mean(0); y=A.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,X in [
    ("t",t[:,None]),("d",d[:,None]),("m",m[:,None]),
    ("t,m",np.c_[t,m]),("d,c",np.c_[d,c])]:
    Z=np.c_[np.ones(128),X]; beta=np.linalg.lstsq(Z,y,rcond=None)[0]
    err=y-Z@beta
    print(name, "coefficients",beta,"residual std",err.std(),"R2",1-np.var(err)/np.var(y))
    for frac in [.8,.9]:
        keep=np.abs(d-np.median(d))<=np.quantile(np.abs(d-np.median(d)),frac)
        coef=np.linalg.lstsq(Z[keep],y[keep],rcond=None)[0]
        print(" trimmed",frac,coef)
print("bias correlations y,t,m,d,c",np.corrcoef(np.stack([a,y,t,m,d,c])))
print("rowmean by d octiles")
for idx in np.array_split(np.argsort(d),8):
    print("d",d[idx].mean(),"Amean",y[idx].mean(),"t",t[idx].mean(),"m",m[idx].mean(),"bias",a[idx].mean())
print("rowmean by t octiles")
for idx in np.array_split(np.argsort(t),8):
    print("t",t[idx].mean(),"Amean",y[idx].mean(),"d",d[idx].mean(),"bias",a[idx].mean())
# Correlations of output-class contrasts with the fc1 row-mean direction.
print("each B row's correlation with fc1 row means",np.array([np.corrcoef(r,y)[0,1] for r in B]))
print("source contrasts covariance, target contrasts covariance")
R=np.concatenate([B[g]-B[g].mean(0) for g in [[0,1,3],[2,8,10],[5,6,7]]])
print("source residual coordinate sd quantile",np.quantile(np.sqrt(np.sum(R**2,axis=0)/6),[0,.1,.5,.9,1]))
print("fc1 rowmean variance",np.var(y),"fc1 rowmean within-row-normalized range",
      np.quantile(y/(np.std(A,axis=1)+1e-10),[0,.1,.5,.9,1]))
print("head weight skewness A row entries",np.quantile(stats.skew(A,axis=1),[0,.1,.5,.9,1]))
