# WHY: Construct and inspect weight/statistic-only compression metrics.
import numpy as np
from scipy.special import ndtr
A=np.load("/work/source_arrays.npz")
X=A["X_cal"]; W0=A["W"]
m=X.mean(0)
S=(X-m).T@(X-m)/3
H=np.column_stack([A["D1"], A["e1"]])
G=H@H.T
sd=np.sqrt(np.diag(G))
rr=np.clip(G/np.outer(sd,sd),-1,1)
# Centered angular kernel: a PSD function of decoder-weight inner products.
K=np.outer(sd,sd)/(2*np.pi)*(np.sqrt(np.maximum(0,1-rr*rr))+
                           (np.pi-np.arccos(rr))*rr-1)
Sd=A["D2"]@K@A["D2"].T
Sd=(Sd+Sd.T)/2
Sd*=np.trace(S)/np.trace(Sd)
# Shrink the four-image covariance toward decoder geometry with diagonal protection.
diag_prior=0.5*np.diag(Sd)+0.5*np.diag(S)
floor=0.001*np.trace(S)/64
diag_prior=np.maximum(diag_prior,floor)
Sdecoder=0.20*S+0.60*Sd+0.20*np.diag(diag_prior)
# Independent-pixel alternative, also with explicit mean preservation pressure.
Sdiagonal=0.25*S+0.75*np.diag(diag_prior)
# A local spatial prior independent of decoder correlations.
pos=np.array([(r,c) for r in range(8) for c in range(8)])
dist=np.sum((pos[:,None,:]-pos[None,:,:])**2,axis=-1)
spatial=np.exp(-dist/2)
Ss=spatial*np.sqrt(np.outer(diag_prior,diag_prior))
Sspatial=0.25*S+0.50*Ss+0.25*np.diag(diag_prior)
P=A["M"].T@A["M"]+A["L"].T@A["L"]
print("head row squared norms, M",np.round(np.sum(A["M"]**2,axis=1),4))
print("head row squared norms, L",np.round(np.sum(A["L"]**2,axis=1),4))
print("calibration covariance trace",np.trace(S))
print("decoder-derived covariance diagonal")
print(np.round(np.diag(Sd).reshape(8,8),4))
print("decoder covariance eigenvalues",np.round(np.linalg.eigvalsh(Sd)[::-1],5))
for name,Sc in [("decoder",Sdecoder),("diagonal",Sdiagonal),("spatial",Sspatial)]:
    C=Sc+np.outer(m,m)
    ev,Q=np.linalg.eigh(C)
    Cr=(Q*np.sqrt(ev))@Q.T
    sv=np.linalg.svd(W0@Cr,compute_uv=False)
    # Only products with supplied summary statistics, not individual images.
    qmean=W0@m+A["b"]
    qvar=np.einsum("ij,jk,ik->i",W0,Sc,W0)
    p=ndtr(qmean/np.sqrt(np.maximum(qvar,1e-14)))
    print(name, "rank32 weighted residual",np.sqrt(np.sum(sv[32:]**2)/np.sum(sv**2)),
          "gate-probability quantiles",np.round(np.quantile(p,[0,.1,.25,.5,.75,.9,1]),4))
np.savez("/work/metrics.npz",m=m,S=S,Sdecoder=Sdecoder,Sdiagonal=Sdiagonal,
         Sspatial=Sspatial,P=P)
