# WHY: Construct and inspect weight-derived metrics for joint tensor compression.
# All calculations use supplied weights and stored BN statistics, not network evaluations.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize_scalar
D=np.load("/work/source_weights.npz")
N=np.load("/work/folded.npz")
V=N["V"]; F=N["F"]
g5=D["bn5_gamma"].astype(float); b5=D["bn5_beta"].astype(float)
t5=b5/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mean5=g5*phi+b5*ndtr(t5)
var5=(g5*g5+b5*b5)*ndtr(t5)+g5*b5*phi-mean5**2
w5=D["conv5_w"].astype(float).reshape(128,-1)
u5=w5/np.linalg.norm(w5,axis=1)[:,None]
G5=np.clip(u5@u5.T,-1,1)
C5=np.zeros((128,128))
for m in range(1,25):
    hm=ndtr(t5) if m==1 else phi*eval_hermitenorm(m-2,-t5)/np.sqrt(factorial(m))
    c=g5*hm
    C5+=np.outer(c,c)*G5**m
C5+=np.diag(np.maximum(0,var5-np.diag(C5)))
w6=D["conv6_w"].astype(float).reshape(128,128,7)
offset=np.arange(7)-3
valid=np.array([[np.mean([(0<=h+a<8 and 0<=h+b<8) for h in range(8)]) for b in offset] for a in offset])
dist=np.abs(offset[:,None]-offset[None,:])
# Per-offset weight contractions with the channel metric.
H=np.einsum("ick,cd,jdl->ijkl",w6,C5,w6,optimize=True)
target=D["bn6_var"].astype(float)
def fitrho(rho, ret=False):
    S=(rho**dist)*valid
    K=np.einsum("ijkl,kl->ij",H,S)
    pv=np.maximum(np.diag(K),1e-12)
    scale=np.exp(np.mean(np.log(target/pv)))
    err=np.mean(np.log(pv*scale/target)**2)
    return (err,scale,K) if ret else err
res=minimize_scalar(fitrho,bounds=(0,.98),method="bounded")
err,scale,K=fitrho(res.x,True)
print("BN-derived channel variances",np.quantile(var5,[0,.25,.5,.75,1]))
print("Spatial covariance prior: rho, scale, log-RMS",res.x,scale,np.sqrt(err))
print("Predicted/BN6 variance ratios",np.quantile(scale*np.diag(K)/target,[0,.1,.25,.5,.75,.9,1]))
Gcov=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
Uraw=V/np.linalg.norm(V,axis=1)[:,None]
Graw=Uraw@Uraw.T
Wp=np.stack([w6[:,:,[(0<=h+k-3<8) for k in range(7)]].sum(2) for h in range(8)],axis=-1).reshape(128,-1)
Gpool=Wp@Wp.T
Gpool/=np.sqrt(np.outer(np.diag(Gpool),np.diag(Gpool)))
A=F*D["bn6_gamma"][None,:]
outG=A.T@A
ix=np.triu_indices(128,1)
for name,G in [("raw",Graw),("pooled",Gpool),("covariance",Gcov)]:
    e=np.linalg.eigvalsh(G)[::-1]
    print(name,"Gram alignment",np.corrcoef(G[ix],outG[ix])[0,1],
          "top10/20 energy",np.cumsum(e)[[9,19]]/e.sum(),
          "nearest cosines",np.quantile((G-2*np.eye(128)).max(1),[0,.5,1]))
np.savez("/work/metrics.npz",Graw=Graw,Gpool=Gpool,Gcov=Gcov,C5=C5,mean5=mean5,var5=var5,
         rho=res.x,scale=scale,valid=valid)
