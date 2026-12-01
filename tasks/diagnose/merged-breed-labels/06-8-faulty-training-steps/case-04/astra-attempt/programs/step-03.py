# WHY: Use least squares between weight-derived quantities only, to separate correlated class directions.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]; d=H["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=B.mean(axis=1)
Ac=A-A.mean(axis=1,keepdims=True)
X=np.column_stack([np.ones(128),Ac.T])
for name,v in [
    ("mean",m),
    ("median",np.median(B,axis=1)),
    ("mid80",(np.quantile(B,.1,axis=1)+np.quantile(B,.9,axis=1))/2),
]:
    beta=np.linalg.lstsq(X,v,rcond=None)[0]
    e=v-X@beta
    se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*(e@e)/(128-X.shape[1]))
    print(name,"coeff",beta[1:],"se",se[1:],"residual std",e.std())
    X2=np.column_stack([X,d,np.linalg.norm(B,axis=1)])
    beta2=np.linalg.lstsq(X2,v,rcond=None)[0]
    print(name,"with bias/norm",beta2[1:13])
print("fc2 quantiles")
for j in range(12):
    print(j,np.quantile(A[j],[.2,.3,.4,.5,.6,.7,.8,.9,.95,.98]))
print("fc1 mean correlations with bias/norm:",
      np.corrcoef(m,d)[0,1],np.corrcoef(m,np.linalg.norm(B,axis=1))[0,1])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
for group in groups:
    print("group",group)
    for j in group:
        v=A[j]-A[group].mean(axis=0)
        print(j,"centered contrast",np.corrcoef(v,m)[0,1],
              "sign contrast",np.corrcoef(np.sign(v),m)[0,1])
