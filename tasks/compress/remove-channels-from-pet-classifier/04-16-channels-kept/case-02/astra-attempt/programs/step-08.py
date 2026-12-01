# WHY: Construct a shrinkage weight-space metric using only convolution weights and stored BN statistics.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/folded.npz")
s=np.load("/work/tensor_setup.npz")
a=np.load("/work/alternative_metric.npz")
w=np.load("/work/source_weights.npz")
C=z["C"].reshape(128,128,7)
cov5=a["cov5"]
g5=w["bn5_gamma"].astype(float); be5=w["bn5_beta"].astype(float)
t5=be5/g5
mu5=g5*np.exp(-t5*t5/2)/np.sqrt(2*np.pi)+be5*ndtr(t5)
valid=np.array([[0<=r+k-3<8 for k in range(7)] for r in range(8)],float)
tapmetric=valid.T@valid/8
# These are contractions of convolution weights with an inferred mean statistic.
posmean=np.einsum("nik,i,rk->nr",C,mu5,valid,optimize=True)
posmean-=posmean.mean(1,keepdims=True)
poscov=posmean@posmean.T/8
indep=np.einsum("nik,ij,mjl,kl->nm",C,cov5,C,np.diag(np.diag(tapmetric)),optimize=True)
common=np.einsum("nik,ij,mjl,kl->nm",C,cov5,C,tapmetric,optimize=True)
target=np.sum(z["gamma"]**2)
r=float(np.clip((target-np.trace(indep)-np.trace(poscov))/
                (np.trace(common)-np.trace(indep)),0,1))
spatial=(1-r)*indep+r*common+poscov
predvar=np.diag(spatial).copy()
Ksp=spatial/np.sqrt(predvar[:,None]*predvar[None,:])
Kmix=(a["Kiso"]+a["K6"]+Ksp)/3
ev,V=np.linalg.eigh(Kmix)
U=(V*np.sqrt(np.maximum(ev,1e-12)))@V.T
coeff=s["coeff"]; E=s["E"]; EE=E.T@E
local=np.array([np.sum(EE*np.outer(co,co)*Kmix**(m+1))
                for m,co in enumerate(coeff)])
print("Trace-calibrated common vertical covariance fraction",r)
print("Spatial marginal-variance ratio quantiles",
      np.quantile(predvar/(z["gamma"]**2),[0,.1,.5,.9,1]))
ix=np.triu_indices(128,1)
print("Metric correlations:",np.corrcoef(np.stack([a["Kiso"][ix],a["K6"][ix],Ksp[ix]])))
print("Blended metric eigenvalue range",ev[[0,-1]])
data={k:s[k] for k in s.files}
data.update(U=U,local=local)
np.savez("/work/tensor_setup_blended.npz",**data)
np.savez("/work/spatial_metric.npz",Ksp=Ksp,Kmix=Kmix,r=r,predvar=predvar)
