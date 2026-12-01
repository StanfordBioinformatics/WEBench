# WHY: Estimate an analytic covariance metric from folded weight geometry, then inspect deblurring coefficient errors.
# The optimization target is equal weighted kernel norms, not any evaluated network behavior.
import numpy as np, sys
from scipy.optimize import least_squares
sys.path.insert(0,"/work")
from operator_design import coefficient_projection, transform
z=np.load("/work/source_weights.npz"); k=z["conv1_w"]; b=z["conv1_b"]
N=192
f=np.fft.fftfreq(N)*2*np.pi
r2=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
coords=np.column_stack([yy.ravel(),xx.ravel()])
dy=coords[:,None,0]-coords[None,:,0]; dx=coords[:,None,1]-coords[None,:,1]
centers=np.arange(0,64,2)
validy=(centers[:,None]+coords[None,:,0]>=0)&(centers[:,None]+coords[None,:,0]<64)
validx=(centers[:,None]+coords[None,:,1]>=0)&(centers[:,None]+coords[None,:,1]<64)
mask=(validy.astype(float).T@validy/32)*(validx.astype(float).T@validx/32)
a=k.reshape(32,3,15)
def metric(alpha):
    S=(r2+(2*np.pi/64)**2)**(-alpha/2); S/=S.sum()
    C=np.fft.ifft2(S).real*N*N
    return C[dy%N,dx%N]*mask
def parameters(t):
    alpha=t[0]; rho=t[1]
    scales=np.exp(t[2:5])
    cov=((1-rho)*np.eye(3)+rho*np.ones((3,3)))*scales[:,None]*scales[None,:]
    return alpha,cov
def objective(t):
    alpha,cov=parameters(t)
    Q=metric(alpha)
    E=np.einsum("oia,ab,ij,ojb->o",a,Q,cov,a,optimize=True)
    # Weak shrinkage discourages unjustified large RGB variance differences.
    return np.r_[np.log(E), .25*(t[2:5]-np.mean(t[2:5]))]
res=least_squares(objective,[3.5,.95,.1,.1,.1],bounds=([2,.5,-1,-1,-1],[4.5,.995,1,1,1]),
                  loss="soft_l1",f_scale=.25,xtol=1e-10,ftol=1e-10,gtol=1e-10)
alpha,cov=parameters(res.x)
print("coefficient-normalization prior alpha",alpha)
print("RGB covariance metric:\n",cov)
print("coefficient normalization log residual SD",np.std(objective(res.x)[:32]))
T,G,H,Q,S,f=coefficient_projection(z["cam_blur"],alpha=alpha,N=N)
kp=transform(k,T); ap=kp.reshape(32,3,15)
E=np.einsum("oia,ab,ij,ojb->o",a,Q,cov,a,optimize=True)
Ep=np.einsum("oia,ab,ij,ojb->o",ap,G,cov,ap,optimize=True)
Cross=np.einsum("oia,ab,ij,ojb->o",ap,H,cov,a,optimize=True)
scale=np.sqrt(E/Ep)
coherence=Cross/np.sqrt(E*Ep)
print("per-filter energy, projection gain, coherence:")
for i in range(32): print(i,round(float(E[i]),4),round(float(scale[i]),4),round(float(coherence[i]),4))
print("aggregate error before projection",
      np.einsum("oia,ab,ij,ojb->",a,G-H-H.T+Q,cov,a,optimize=True)/E.sum())
print("aggregate error after projection",(Ep.sum()-2*Cross.sum()+E.sum())/E.sum())
print("aggregate error after norm correction",(2*E.sum()-2*(Cross*scale).sum())/E.sum())
np.savez("/work/normalization_prior.npz",alpha=alpha,cov=cov,T=T,G=G,H=H,Q=Q,k=kp,scale=scale,coherence=coherence)
