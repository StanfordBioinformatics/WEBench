# WHY: Identify near-initialization weight structure that should be preserved during repair.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
Ac=A-A.mean(1,keepdims=True)
s=[0,1,2,4,5,6,7,8,10]; t=[3,9,11]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("index: Amean, Acnorm, Abias, Bmin, Bmax, Bnorm, Bsource_mean, Btarget_mean, B weights")
for i in np.argsort(np.linalg.norm(Ac,axis=1)):
    if np.linalg.norm(Ac[i])<.74 or np.max(np.abs(B[:,i]))<.105:
        print(i,round(A[i].mean(),4),round(np.linalg.norm(Ac[i]),4),round(b[i],4),
              round(B[:,i].min(),4),round(B[:,i].max(),4),round(np.linalg.norm(B[:,i]),4),
              round(B[s,i].mean(),4),round(B[t,i].mean(),4),B[:,i])
print("Output columns fully within initialization bound:",np.flatnonzero(np.max(np.abs(B),axis=0)<1/np.sqrt(128)))
print("Fc1 row norm vs outgoing column norm correlation",
      np.corrcoef(np.linalg.norm(Ac,axis=1),np.linalg.norm(B,axis=0))[0,1])
print("A centered row fourth moments over variance squared quantiles",
      np.quantile(np.mean(Ac**4,axis=1)/np.mean(Ac**2,axis=1)**2,[0,.1,.25,.5,.75,.9,1]))
print("Bias/means for untrained-looking columns")
mask=np.max(np.abs(B),axis=0)<1/np.sqrt(128)
print("count",mask.sum(),"mean rowmean",A[mask].mean(),"std rowmean",A[mask].mean(1).std(),
      "rowmeans",A[mask].mean(1))
