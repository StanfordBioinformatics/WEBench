# WHY: Construct weight-derived Gram matrices and measure polynomial weight-tensor energies; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
D=np.load("/work/source_weights.npz")
Q=D["conv6_w"].reshape(128,-1)/np.sqrt(D["bn6_var"][:,None]+1e-5)
F=D["fc1_w"]*D["bn6_gamma"][None,:]
t=D["bn6_beta"]/D["bn6_gamma"]
def hc(t,n):
    if n==0: return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    if n==1: return ndtr(t)
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)*eval_hermitenorm(n-2,-t)*np.exp(-.5*gammaln(n+1))
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-15))
    return np.clip(G/d[:,None]/d[None,:],-1,1)
Craw=corr(Q@Q.T)
W5=D["conv5_w"].reshape(128,-1)
C5=corr(W5@W5.T)
t5=D["bn5_beta"]/D["bn5_gamma"]
S5=np.zeros((128,128))
for n in range(1,41):
    v=D["bn5_gamma"]*hc(t5,n)
    S5+=np.outer(v,v)*(C5**n)
# Correct the small omitted diagonal tail using the exact scalar formula.
m5=D["bn5_gamma"]*hc(t5,0)
second=(D["bn5_gamma"]**2+D["bn5_beta"]**2)*ndtr(t5)+D["bn5_beta"]*D["bn5_gamma"]*np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
v5=second-m5*m5
S5+=np.diag(v5-np.diag(S5))
q=Q.reshape(128,128,7)
mats={"raw":Craw}
for rho in [0.0,0.5,0.8]:
    R=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
    # Spatially stationary, separable weight metric.
    G=np.einsum("ict,cd,tu,jdu->ij",q,S5,R,q,optimize=True)
    mats[f"prior{rho}"]=corr(G)
    print("prior rho",rho,"standardized variance quantiles",np.quantile(np.diag(G),[0,.1,.5,.9,1]))
J=F.T@F
for name,C in mats.items():
    ens=[]
    K=np.zeros((128,128))
    for n in range(1,21):
        v=hc(t,n)
        Kn=np.outer(v,v)*C**n
        ens.append(np.sum(J*Kn))
        K+=Kn
    eig=np.linalg.eigvalsh(F@K@F.T)[::-1]
    print(name,"tensor energies n1..8",np.round(ens[:8],4),"linear fraction",ens[0]/sum(ens))
    print("eigen energy fractions 8,12,16", [sum(eig[:k])/sum(eig) for k in [8,12,16]])
np.savez("/work/geometry.npz",**mats,S5=S5,m5=m5,v5=v5)
