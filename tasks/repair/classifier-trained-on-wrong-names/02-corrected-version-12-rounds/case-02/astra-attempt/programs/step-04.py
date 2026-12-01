# WHY: Use weight statistics to estimate the broad fc1 shift and residual class geometry.
import numpy as np
z=np.load("/work/weights.npz"); A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
D=np.array([0,3,4,5,7,8,9,10,11]); T=np.array([1,2,6])
m=A.mean(1); sd=A.std(1)
d=B[T].mean(0)-B[D].mean(0)
r=d/(B[D].std(0)+1e-12)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
for lo,hi in [(-10,0),(0,.5),(.5,1),(1,2),(2,10)]:
    k=(r>=lo)&(r<hi)
    print("suppression/within-class sd",lo,hi,"n",k.sum(),
          "rowmean mean/std",m[k].mean(),m[k].std(),
          "bias mean/std",a[k].mean(),a[k].std(),
          "target mean",B[T][:,k].mean(),"donor mean",B[D][:,k].mean())
for lo,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,.02),(.02,1)]:
    k=(m>=lo)&(m<hi)
    print("rowmean range",lo,hi,"n",k.sum(),"mean",m[k].mean(),
          "bias",a[k].mean(),"d",d[k].mean())
# Linear least squares between head weight tensors, not behavior.
X=np.c_[np.ones(128),B.T]
c=np.linalg.lstsq(X,m,rcond=None)[0]
print("fc1 rowmean regressed on fc2 weight rows: intercept and coefficients",c)
print("residual sd",np.std(m-X@c))
print("baseline median rowmean with r<.5",np.median(m[r<.5]),"mean",m[r<.5].mean())
# Group-aware output projection and its weight-only geometry.
Bc=B.copy(); bc=b.copy()
Bc[D]-=B[D].mean(0); Bc[T]-=B[T].mean(0)
bc[D]-=b[D].mean(); bc[T]-=b[T].mean()
G=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
for g,t in zip(G,T):
    ds=[i for i in g if i!=t]
    mu=Bc[ds].mean(0)
    inds=np.triu_indices(3,1)
    pair=(Bc[ds]@Bc[ds].T)[inds].mean()
    cross=Bc[t]@mu
    print("group",g,"donor pair",pair,"target-mean donor",cross,
          "mean norm2",mu@mu,"excess coefficient",(cross-pair)/(mu@mu))
    print("group residual norms",np.linalg.norm(Bc[g]-Bc[g].mean(0),axis=1))
