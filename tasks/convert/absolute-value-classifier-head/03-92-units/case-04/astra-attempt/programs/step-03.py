# WHY: Compute weight geometry in a summary-statistic metric and identify likely affine/dead additions.
import numpy as np
z=np.load("/work/supplied.npz"); t=np.load("/work/summaries.npz")
w,b,A=z["src_W"],z["src_b"],z["src_A"]
mu,cov=t["mean"],t["cov"]
u=np.c_[w,b]; s=np.linalg.norm(u,axis=1); un=u/s[:,None]; B=A*s
dot=un@un.T
ad=np.sqrt(np.maximum(0,2-2*np.abs(np.clip(dot,-1,1))))
pairs=[(i,j) for i in range(128) for j in range(i+1,128) if ad[i,j]<.02]
paired=set(sum(([i,j] for i,j in pairs),[]))
mean=w@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",w,cov,w)))
ratio=mean/sd
print("pair count",len(pairs),"unpaired",128-len(paired))
print("Summary affine means/stds, sorted by standardized mean")
for i in np.argsort(ratio):
    print(i, "mean",round(mean[i],5),"sd",round(sd[i],5),
          "ratio",round(ratio[i],5), "outnorm",round(np.linalg.norm(B[:,i]),5),
          "paired" if i in paired else "")
print("Singular values of affine remainder A W / 2:",np.linalg.svd(A@w/2,compute_uv=False))
print("Singular values covariance-weighted:")
sv,ev=np.linalg.eigh(cov)
sq=ev*np.sqrt(np.maximum(sv,0))
print(np.linalg.svd((A@w/2)@sq,compute_uv=False))
np.savez("/work/geometry.npz",pairs=np.array(pairs),mean=mean,sd=sd,ratio=ratio)
