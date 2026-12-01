# WHY: Construct local folded weight maps and inspect their linear ranks; no network is evaluated.
import numpy as np
from scipy.special import ndtr
W=np.load("/work/source_weights.npz"); S=np.load("/work/weight_scales.npz"); H=np.load("/work/folding_geometry.npz")
A={i:S[f"A{i}"] for i in range(2,7)}
mu={i:S[f"mu{i}"] for i in range(1,6)}
C=H["Cfull"]; mut=np.tile(mu[1],4)
# Bilinear/clamped projection of the conv2 stencil onto four conv1 sites.
w=W["conv2_w"].copy()
fy=np.array([np.mean((np.arange(16)*2-2+j>=0)&(np.arange(16)*2-2+j<32)) for j in range(5)])
fx=np.array([np.mean((np.arange(16)*2-1+j>=0)&(np.arange(16)*2-1+j<32)) for j in range(3)])
w*=fy[None,None,:,None]*fx[None,None,None,:]
wy=np.array([[1,0],[1,0],[.5,.5],[0,1],[0,1]])
wx=np.array([[1,0],[.5,.5],[0,1]])
B2=np.zeros((64,128))
for y in range(2):
    for x in range(2):
        B2[:,32*(2*y+x):32*(2*y+x+1)]=np.einsum("oijk,j,k->oi",w,wy[:,y],wx[:,x])
assert np.allclose(B2.reshape(64,4,32).sum(1),A[2])
def gaussian_norm_offset(b,sd):
    sd=np.maximum(sd,1e-12)
    z=b/sd
    return sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)+b*ndtr(z)
sd2=np.sqrt(np.maximum(np.diag(B2@C@B2.T),1e-12))
rho=np.minimum(sd2/(mu[2]*np.sqrt(2*np.pi)),1.)
gain2=.5+.5*rho*rho
b2=mu[2]*np.sqrt(1-rho*rho)
b2+=gain2*(W["conv2_b"]+A[2]@mu[1])
# Analytic normalization from the inferred weight scales, not measured activations.
n2=mu[2]/np.maximum(gaussian_norm_offset(b2,gain2*sd2),1e-12)
gain2*=n2;b2*=n2
a2=gain2[:,None]*B2
d2=gain2*ndtr(b2/(gain2*sd2))
L2=d2[:,None]*B2
B3=A[3]@L2
sd3=np.sqrt(np.maximum(np.diag(B3@C@B3.T),1e-12))
b3=mu[3]-.399*sd3+(W["conv3_b"]+A[3]@mu[2])
gain3=mu[3]/np.maximum(gaussian_norm_offset(b3,sd3),1e-12)
a3=gain3[:,None]*B3;b3*=gain3
d3=gain3*ndtr(b3/(gain3*sd3))
L3=d3[:,None]*B3
T=A[6]@(.5*A[5])@(.78*(np.eye(96)+A[4]))
a=np.vstack([a2,a3]);b=np.r_[b2,b3]
V=np.hstack([T@(d3[:,None]*A[3]),T])
K=-T@L3
F=W["fc1_w"]; Chead=W["fc2_w"]-W["fc2_w"].mean(0)
J=.5*(Chead*H["df"])@F
evals,evecs=np.linalg.eigh(C)
Lc=(evecs*np.sqrt(np.maximum(evals,1e-9)))@evecs.T
metric=np.vstack([J,.1*np.eye(128)])
sv=np.linalg.svd(metric@K@Lc,compute_uv=False)
cum=np.cumsum(sv*sv)/sum(sv*sv)
print("projected conv2 norm quantiles",np.round(np.quantile(sd2,[0,.25,.5,.75,1]),3))
print("conv2 folding slope quantiles",np.round(np.quantile(d2,[0,.25,.5,.75,1]),3))
print("conv3 folding slope quantiles",np.round(np.quantile(d3,[0,.25,.5,.75,1]),3))
print("local linear term energy",[(r,round(float(cum[r-1]),5)) for r in [4,7,8,10,12,16,24,32]])
print("max weight magnitudes",float(np.abs(a).max()),float(np.abs(V).max()),float(np.abs(K).max()))
np.savez("/work/local_design.npz",a=a,b=b,V=V,K=K,C=C,Lc=Lc,mut=mut,J=J,
         mu=np.r_[mu[2],mu[3]],d2=d2,d3=d3,B2=B2,B3=B3)
