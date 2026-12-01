# WHY: Estimate signal versus filter variation in a weight-only rank-one correction profile.
import numpy as np
Z=np.load("/work/source_weights.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
r=R["dm"]; b=Z["conv5_b"]; p=np.array([.625,.75,.875,1,.875,.75,.625]); pn=p/p.sum()
C=np.column_stack([r,b,np.ones(128)])
G6=np.einsum("ois,ojs->ij",B,B)
GP=G6+.3*np.trace(G6)/128*np.eye(128)
invC=np.linalg.solve(GP,C); q=invC@np.linalg.solve(C.T@invC,np.array([1.,0.,0.]))
V=np.einsum("o,ois->is",q,A)
profile=V@pn
mean=profile.mean()
profile/=mean
V/=mean
# Use conv6's healthy spatial covariance as a reference for DC/non-DC filter variance.
Bflat=B.reshape(-1,7)
spcov=np.cov(Bflat,rowvar=False,bias=True)
P=np.eye(7)-np.outer(np.ones(7),pn)
dc_var=pn@spcov@pn
non_dc_var=np.trace(P@spcov@P.T)/7
ratio=dc_var/non_dc_var
observed=profile.var()
noise=np.mean((V-profile[:,None])**2)*ratio
shrink=max(0.,1-noise/observed)
est=1+shrink*(profile-1)
positive_est=np.maximum(est,0); positive_est/=positive_est.mean()
print("profile mean/variance",profile.mean(),observed)
print("healthy spatial reference DC/non-DC variance ratio",ratio)
print("estimated ordinary-filter variance",noise,"shrinkage coefficient",shrink)
print("raw profile quantiles",np.quantile(profile,[0,.1,.25,.5,.75,.9,1]))
print("shrunk positive profile quantiles",np.quantile(positive_est,[0,.1,.25,.5,.75,.9,1]))
print("relative nonuniformity",np.std(positive_est))
np.savez("/work/input_profile.npz",profile=profile,estimated=positive_est,shrink=np.array(shrink))
