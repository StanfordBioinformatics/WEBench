# WHY: Identify weight-space redundancy and certify sign-stable units over the full box.
import numpy as np
z=np.load("/work/supplied.npz")
w,b,A=z["src_W"],z["src_b"],z["src_A"]
lo,hi=z["box_lo"],z["box_hi"]
u=np.c_[w,b]; s=np.linalg.norm(u,axis=1); un=u/s[:,None]; B=A*s[None,:]
dot=un@un.T
ad=np.sqrt(np.maximum(0,2-2*np.abs(np.clip(dot,-1,1))))
np.fill_diagonal(ad,np.inf)
print("All augmented-direction pairs at distance < 0.1:")
for i,j in zip(*np.where(np.triu(ad<.1,1))):
    sign=np.sign(dot[i,j])
    print(i,j,"dist",ad[i,j],"orientation",sign,"outcos",
          B[:,i]@B[:,j]/np.linalg.norm(B[:,i])/np.linalg.norm(B[:,j]),
          "outsum",np.linalg.norm(B[:,i]+B[:,j]),
          "outdiff",np.linalg.norm(B[:,i]-B[:,j]))
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
print("Box-positive",np.where(lower>=0)[0])
print("Box-negative",np.where(upper<=0)[0])
print("Bounds and output norms for all units")
for i in range(128):
    print(i, "bias",round(b[i],5), "bounds",round(lower[i],5),round(upper[i],5),
          "in-norm",round(s[i],5),"out-norm",round(np.linalg.norm(B[:,i]),5),
          "nearest-abs",int(np.argmin(ad[i])),round(ad[i].min(),6))
# Save mean/covariance only for weight-space metrics; these are not activations.
x=z["calibration"]
mu=x.mean(axis=0); xc=x-mu; cov=xc.T@xc/len(x)
np.savez("/work/summaries.npz",mean=mu,cov=cov)
print("feature mean norm",np.linalg.norm(mu),"cov trace",np.trace(cov))
