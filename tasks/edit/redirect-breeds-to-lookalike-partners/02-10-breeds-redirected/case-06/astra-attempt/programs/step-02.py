# WHY: Measure weight geometry only, including feature-coordinate structure and conditioning.
import numpy as np
A=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
B=np.asarray(W["fc1_w"],dtype=np.float64)
R=np.asarray(W["redirect"],dtype=int)
Ac=A-A.mean(axis=0)
print("centered head singular values:", np.round(np.linalg.svd(Ac,compute_uv=False),4))
print("fc1 singular values (quantiles):",np.round(np.quantile(np.linalg.svd(B,compute_uv=False),[0,.1,.25,.5,.75,.9,1]),4))
print("fc1 row means (quantiles):",np.round(np.quantile(B.mean(axis=1),[0,.1,.25,.5,.75,.9,1]),5))
print("head column means (quantiles):",np.round(np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]),5))
print("head column standard deviations (quantiles):",np.round(np.quantile(A.std(axis=0),[0,.1,.25,.5,.75,.9,1]),5))
print("correlation fc1 row mean / head col std:", np.corrcoef(B.mean(axis=1),A.std(axis=0))[0,1])
print("correlation fc1 row mean / head col mean:", np.corrcoef(B.mean(axis=1),A.mean(axis=0))[0,1])
print("centered weight quantiles by output row:")
for i in range(20):
    print(i,np.round(np.quantile(Ac[i],[0,.1,.25,.5,.75,.9,1]),4))
print("pair mean, half-difference norms and upper-envelope lift:")
for s,t in R:
    m=(Ac[s]+Ac[t])/2
    d=(Ac[s]-Ac[t])/2
    print(int(s),int(t),"mean",round(np.linalg.norm(m),4),
          "difference",round(np.linalg.norm(d),4),
          "L1 difference",round(np.linalg.norm(d,1),4),
          "envelope mean",round(np.maximum(Ac[s],Ac[t]).mean(),4))
K=B@B.T
K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
print("fc1 row cosine off-diagonal quantiles:",
      np.round(np.quantile(K[~np.eye(128,dtype=bool)],[0,.1,.25,.5,.75,.9,1]),4))
print("head/fc1 geometry:")
for s,t in R:
    d=(Ac[s]-Ac[t])/2
    pos=np.maximum(d,0)
    neg=np.maximum(-d,0)
    def cos(x,y):
        return np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
    print(int(s),int(t),"opposite-side upstream cosine",round(cos(pos@B,neg@B),4),
          "mean upstream norm",round(np.linalg.norm(((Ac[s]+Ac[t])/2)@B),4))
