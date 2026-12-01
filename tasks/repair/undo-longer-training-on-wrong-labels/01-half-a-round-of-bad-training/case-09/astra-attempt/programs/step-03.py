# WHY: Estimate drift from independent weight statistics and regressions between weight tensors, not network behavior.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; c=W["fc2_b"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); una=np.array([0,1,3,6])
print("fc2 quantiles [min,.1,.25,.5,.75,.9,max], skew, bias")
print(np.c_[np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,skew(B,axis=1),c])
print("fc1 row distribution quantiles:")
for name,x in [("rowmean",A.mean(1)),("rowmedian",np.median(A,axis=1)),("colmean",A.mean(0)),("bias",b)]:
    print(name,np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
v=B[tar].mean(0)-B[rem].mean(0)
X=np.c_[np.ones(128),v-v.mean()]
for name,y in [("A mean",A.mean(1)),("A median",np.median(A,axis=1)),("bias",b)]:
    t=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"contrast regression",t,"residual std",np.std(y-X@t))
X=np.c_[np.ones(128),(B-B.mean(0)).T]
for name,y in [("A mean",A.mean(1)),("bias",b)]:
    t=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"full class regression",t,"residual std",np.std(y-X@t))
print("fc1 weight vs bias common-mode estimate",np.cov(A.mean(1),b))
for q in [0.1,0.25,0.5,0.75,0.9]:
    y=np.quantile(A,q,axis=1)
    print("row quantile",q,"contrast regression",np.linalg.lstsq(np.c_[np.ones(128),v-v.mean()],y,rcond=None)[0])
print("source fc1 mean by dominant output class:")
labels=B.argmax(0)
for j in range(12):
    ix=labels==j
    print(j,ix.sum(),"Amean",np.mean(A[ix]) if ix.any() else None,
          "B means",B[:,ix].mean(1) if ix.any() else None)
