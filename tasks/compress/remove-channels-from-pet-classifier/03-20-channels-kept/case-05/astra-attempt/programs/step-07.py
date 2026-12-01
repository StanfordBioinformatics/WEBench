# WHY: Derive pooling attenuation and output-importance metrics from kernels and BN arrays only.
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr,eval_hermitenorm,factorial
V=np.load("/work/weights.npz"); M=np.load("/work/metric.npz"); P=np.load("/work/metric_parts.npz")
Z=np.load("/work/folded.npz"); A=Z["A"].reshape(128,128,7); F=Z["F"]
rho=float(M["rho"])
g5=V["bn5_gamma"].astype(float);t5=V["bn5_beta"].astype(float)/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
c5=[g5*ndtr(t5)]+[g5*phi*eval_hermitenorm(n-2,-t5)/factorial(n) for n in range(2,17)]
def rect_corr(r):
    return sum(factorial(n)*c5[n-1]**2*r**n for n in range(1,17))/P["var5"]
latent_rho=brentq(lambda r:np.mean(rect_corr(r))-rho,0,1)
K=V["conv5_w"].astype(float).reshape(128,96,7)
ix=np.arange(7)
T0=latent_rho**np.abs(ix[:,None]-ix[None,:])
norm2=np.einsum("icr,rs,ics->i",K,T0,K,optimize=True)
rx=[]
for dx in range(8):
    T=latent_rho**np.abs(ix[:,None]-ix[None,:]-dx)
    cross=np.einsum("icr,rs,ics->i",K,T,K,optimize=True)
    rx.append(np.mean(rect_corr(np.clip(cross/norm2,-1,1))))
rx=np.asarray(rx);rx[0]=1.
print("derived latent spatial correlation",latent_rho)
print("derived horizontal correlations of layer-5 weight metric",np.round(rx,4))
offset=np.arange(-3,4)
mask=np.array([[0<=y+int(r)<8 for r in offset] for y in range(8)],float)
# Contract channel weights once; spatial covariance then uses only these weight products.
AC=np.einsum("icr,cd,jds->irjs",A,P["C5"],A,optimize=True)
cross=np.empty((8,8,128,128))
for y in range(8):
    for z in range(8):
        T=rho**np.abs(y-z+offset[:,None]-offset[None,:])
        T*=mask[y,:,None]*mask[z,None,:]
        cross[y,z]=np.einsum("irjs,rs->ij",AC,T,optimize=True)
v=np.mean(np.stack([np.diag(cross[y,y]) for y in range(8)]),axis=0)
cross/=np.sqrt(np.outer(v,v))[None,None,:,:]
coeff=M["coeff"]
local=[];pooled=[];ratios=[]
for n in range(1,17):
    Fn=F*coeff[n][None,:]; GG=Fn.T@Fn
    localgram=np.mean(np.stack([cross[y,y]**n for y in range(8)]),axis=0)
    poolgram=np.mean(cross**n,axis=(0,1))
    horiz=(8+2*sum((8-d)*rx[d]**n for d in range(1,8)))/64
    le=factorial(n)*np.sum(GG*localgram)
    pe=factorial(n)*np.sum(GG*poolgram)*horiz
    local.append(le);pooled.append(pe);ratios.append(pe/le)
relative=np.asarray(ratios)/ratios[0]
# Geometric blending keeps the local metric as a conservative component.
pool_weights=np.sqrt(np.clip(relative,0,1))
print("local tensor energies",np.round(local,4))
print("pooled tensor energies",np.round(pooled,4))
print("relative attenuation",np.round(relative,4))
print("conservative pooling weights",np.round(pool_weights,4))
# Independent half-active ReLU-gate metric, including a diagonal safeguard.
C=V["fc2_w"].astype(float)
C-=C.mean(axis=0,keepdims=True)
G=C.T@C
G+=np.diag(np.diag(G))
G/=np.trace(G)/128
ev,U=np.linalg.eigh(G)
Gsqrt=(U*np.sqrt(ev))@U.T
Ginv=(U/np.sqrt(ev))@U.T
print("output metric eigenvalue range",ev.min(),ev.max())
np.savez("/work/objective_metrics.npz",pool_weights=pool_weights,Gsqrt=Gsqrt,Ginv=Ginv,
         attenuation=relative,horizontal=rx)
