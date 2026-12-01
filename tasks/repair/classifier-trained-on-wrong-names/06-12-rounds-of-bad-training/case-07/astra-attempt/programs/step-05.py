# WHY: Compare explicitly defined repairs by weight norms and preserved weight products, not network behavior.
import numpy as np
from scipy.linalg import svd
z=np.load("/work/original.npz")
A=np.column_stack([z["fc1_w"],z["fc1_b"]]); B=np.column_stack([z["fc2_w"],z["fc2_b"]])
S=np.array([1,2,3,4,5,6,7,8,11]); T=np.array([0,9,10])
Bc=B.copy(); Bc[S]-=B[S].mean(0); Bc[T]-=B[T].mean(0)
m=B[T,:128].mean(0); X=Bc[:,:128]
q=m-np.linalg.pinv(X)@X@m
pos=np.maximum(B[T,:128].min(0),0)
names=["unchanged","half_sinkmean","threequarter_orthogonal","full_sinkmean","positive_common"]
dirs=[None,m,q,m,pos]
strengths=[0,.5,.75,1,1]
print("suppression contrast percentiles",
      np.round(np.percentile(B[T,:128].mean(0)-B[S,:128].mean(0),[0,10,25,50,75,90,100]),4))
print("nuisance per-neuron directions for large positive incoming sums:")
inds=np.argsort(A[:,:128].sum(1))[-20:]
print("index, fc1 row sum, sink mean, orthogonal sink mean, positive common")
for i in inds:
    print(i,np.round([A[i,:128].sum(),m[i],q[i],pos[i]],4))
for name,d,a in zip(names,dirs,strengths):
    Ar=A.copy() if d is None else A-a*np.outer(d,d@A/(d@d))
    print(name,"edit norm",np.linalg.norm(Ar-A),"class product shift",np.linalg.norm(X@(Ar-A)),
          "bias shift",np.linalg.norm(Ar[:,-1]-A[:,-1]))
    print("largest original row sums, after edit",np.round(Ar[inds,:128].sum(1),2))
# The common negative direction is used only as a weight-space nuisance direction.
n=B[S,:128].mean(0); n=n/np.linalg.norm(n)
print("source-mean-direction coefficients in corrected output weights",np.round(X@n,4))
print("source-mean direction incoming norm",np.linalg.norm(n@A))
print("coordinate variance: top suppression channels")
for i in np.argsort(B[S,:128].mean(0))[:12]:
    print(i,"source mean",round(B[S,i].mean(),3),
          "within-group source std",np.round([B[g,i].std() for g in [[1,3,11],[4,5,7],[2,6,8]]],3),
          "sink std",round(B[T,i].std(),3),"fc1 norm",round(np.linalg.norm(A[i]),3))
# Weight-only cross-layer regressions quantify group alignment, without producing activations.
src=np.array([B[g].mean(0) for g in [[1,3,11],[4,5,7],[2,6,8]]]); src-=src.mean(0)
tgt=B[T]-B[T].mean(0)
for metric in [np.eye(128),A@A.T]:
    sp=src[:,:128]@metric
    coef=np.sum(sp*tgt[:,:128])/np.sum(sp*src[:,:128])
    print("group coefficient in metric",coef)
