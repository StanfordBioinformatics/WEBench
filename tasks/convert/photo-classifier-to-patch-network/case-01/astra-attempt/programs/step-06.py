# WHY: Derive weight-only scale factors and a stationary filter Gram model for algebraic compression.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq, lsq_linear
d=np.load("/work/source_weights.npz")
f=dict(np.load("/work/algebraic_factors.npz"))
phi=lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
def moments(b,s):
    a=b/s
    mean=s*phi(a)+b*ndtr(a)
    var=(s*s+b*b)*ndtr(a)+b*s*phi(a)-mean*mean
    return mean,np.maximum(var,1e-12),ndtr(a)
def sigma_from_center(mu,b):
    out=[]
    for v,c in zip(mu,b):
        v=max(v,max(c,0)+.005)
        out.append(brentq(lambda s:s*phi(c/s)+c*ndtr(c/s)-v,1e-5,100))
    return np.array(out)
s1=sigma_from_center(f["mu1"],f["beta1"])
s2=sigma_from_center(f["mu2"],f["beta2"])
# Fixed smooth-pooling surrogate: a 0.6-standard-deviation threshold shift.
s3=f["mu3"]/(phi(.6)+.6*ndtr(.6))
b3=f["beta3"]+.6*s3
b4=f["mu3"]+f["beta4"]
s4=sigma_from_center(f["mu4"],b4)
s5=sigma_from_center(f["mu5"],f["beta5"])
print("residual centering inequality violations:",int(np.sum(f["mu4"]<b4)))
for i,s in enumerate([s1,s2,s3,s4,s5],1):
    print("scale",i,np.round(np.percentile(s,[0,10,25,50,75,90,100]),3))
# A PSD stationary covariance basis: luminance and two chromatic axes,
# each with eight spatial correlation lengths.
modes=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
modes/=np.linalg.norm(modes,axis=1)[:,None]
lengths=np.array([0,.6,1.2,2.5,5.,10.,32.,1e6])
coords=np.array([(y,x) for y in range(3) for x in range(5)])
dist=((coords[:,None]-coords[None,:])**2).sum(2)
flat=d["conv1_w"].reshape(32,45)
basis=[]; design=[]
for mode in modes:
    for ell in lengths:
        spatial=np.eye(15) if ell==0 else np.exp(-dist/(2*ell*ell))
        cov=np.kron(np.outer(mode,mode),spatial)
        basis.append(cov)
        design.append(np.einsum("oi,ij,oj->o",flat,cov,flat))
design=np.array(design).T
target=s1*s1
scale=1/np.maximum(target,.1)
# Small fixed Tikhonov term stabilizes this weight-factorization problem.
reg=.01
coef=lsq_linear(np.vstack([design*scale[:,None],reg*np.eye(24)]),
               np.r_[target*scale,np.zeros(24)],bounds=(0,np.inf),
               tol=1e-12).x
print("filter Gram relative residual:",np.linalg.norm((design@coef-target)*scale)/np.sqrt(32))
print("covariance basis coefficients:\n",np.round(coef.reshape(3,8),4))
coords8=np.array([(y,x) for y in range(8) for x in range(8)])
dist8=((coords8[:,None]-coords8[None,:])**2).sum(2)
C=np.zeros((192,192))
for j,mode in enumerate(modes):
    for k,ell in enumerate(lengths):
        spatial=np.eye(64) if ell==0 else np.exp(-dist8/(2*ell*ell))
        C+=coef[j*8+k]*np.kron(np.outer(mode,mode),spatial)
E=np.zeros((128,192))
for p,(cy,cx) in enumerate([(2,2),(2,5),(5,2),(5,5)]):
    for ch in range(32):
        for ic in range(3):
            for y in range(3):
                for x in range(5):
                    E[p*32+ch,ic*64+(cy+y-1)*8+cx+x-2]=d["conv1_w"][ch,ic,y,x]
pre=E@C@E.T
s=np.sqrt(np.maximum(np.diag(pre),1e-12))
rho=np.clip(pre/np.outer(s,s),-1,1)
a=np.tile(f["beta1"],4)/np.tile(s1,4)
g=ndtr(a); ph=phi(a)
arc=(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho)/(2*np.pi)
Ct=np.outer(np.tile(s1,4),np.tile(s1,4))*(np.outer(g,g)*rho+2*np.pi*np.outer(ph,ph)*(arc-1/(2*np.pi)-rho/4))
_,v,_=moments(np.tile(f["beta1"],4),np.tile(s1,4))
rescale=np.sqrt(v/np.maximum(np.diag(Ct),1e-12))
Ct*=np.outer(rescale,rescale)
print("input covariance channel variances",np.diag(C).reshape(3,64).mean(1))
print("patch filter Gram eigenvalue range",np.linalg.eigvalsh(Ct)[[0,-1]])
np.savez("/work/scale_factors.npz",s1=s1,s2=s2,s3=s3,s4=s4,s5=s5,b3=b3,b4=b4,
         E=E,Ct=Ct,cov_coeff=coef,input_cov=C)
