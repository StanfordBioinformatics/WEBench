# WHY: Test upstream-weight-derived channel-scale priors, without evaluating any network input.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/weights.npz"); b=np.load("/work/boundary_diag.npz")
def spatial_sum(w,h,width,dh=1,dw=1):
    kh,kw=w.shape[2:]
    yy=np.arange(kh)-kh//2; xx=np.arange(kw)-kw//2
    fac=(1-np.abs(yy)*dh/h)[:,None]*(1-np.abs(xx)*dw/width)[None,:]
    return (w*fac).sum((2,3))
S3=spatial_sum(z["conv3_w"],16,16,2,2)
s=S3.sum(1)
coef=np.linalg.lstsq(np.c_[s,np.ones(96)],z["conv3_b"],rcond=None)[0]
mu2=-coef[0]; beta3=z["conv3_b"]+mu2*s
print("conv3 folded-bias fit: mean-scale",mu2,"beta mean/std",beta3.mean(),beta3.std())
beta3-=beta3.mean()
# Gram-based covariance-shaped metrics. No activation samples are generated.
K=z["conv2_w"].reshape(64,-1)
rho=K@K.T; rho=rho/np.sqrt(np.outer(np.diag(rho),np.diag(rho)))
rho=np.clip(rho,-1,1)
R=(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)/(np.pi-1)
metrics={"identity":np.eye(64),"filtergram":rho,"rectified_filtergram":R}
D=b["linear"]
freq=np.zeros(16,int)
for metric,V in metrics.items():
    K3=z["conv3_w"].reshape(96,64,9)
    diagvar=np.einsum("oik,ij,ojk->o",K3,V,K3)
    sumvar=np.einsum("oi,ij,oj->o",K3.sum(2),V,K3.sum(2))
    for spatialcorr in [0.,.25,.5]:
        sd=np.sqrt(np.maximum((1-spatialcorr)*diagvar+spatialcorr*sumvar,1e-8))
        sd/=sd.mean()
        for mu in [.45,.55,.65]:
            for betafac in [0.,.5,1.]:
                m=mu*sd+betafac*beta3
                r=z["conv4_b"]+b["C"]@m
                cf=np.linalg.solve(D@D.T+.5*np.eye(16),D@r)
                freq[np.argsort(cf)[:3]]+=1
                if mu==.55 and betafac==1.:
                    print(metric,"spatialcorr",spatialcorr,"moment std",round(m.std(),3),
                          "coeff",np.round(cf,2),"lowest",np.argsort(cf)[:6])
print("Top-three frequencies across 81 upstream weight priors",freq)
np.savez("/work/upstream_priors.npz",beta3=beta3,**metrics)
