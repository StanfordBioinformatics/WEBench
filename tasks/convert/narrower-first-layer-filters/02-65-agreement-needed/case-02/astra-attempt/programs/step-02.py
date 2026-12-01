# WHY: Analyze coefficient-space norms under analytic smoothness metrics.
# The optimization uses only supplied weights and a folded-BN scale prior;
# it does not use images, network outputs, or activations.
import numpy as np
from scipy.optimize import least_squares

z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
U = np.array([[1,1,1], [1,-1,0], [1,1,-2]], dtype=float)
U /= np.linalg.norm(U, axis=1)[:,None]
wc = np.einsum("ac,ocuv->oauv", U, w).reshape(32,3,15)
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d2 = ((pos[:,None,:]-pos[None,:,:])**2).sum(axis=-1)
valid = np.array([[(0<=2*i+y<64) and (0<=2*j+x<64)
                   for y,x in pos] for i in range(32) for j in range(32)],float)
M = valid.T @ valid / len(valid)
outer = np.einsum("oci,ocj->ocij",wc,wc)

print("Color-mode energies (L, R-G, R+G-2B) by filter:")
print(np.round(np.sum(wc**2,axis=2),3))

def covs(p, mask):
    vl,vr,vb,bl,bc,tl,tc=np.exp(p)
    kl=(1+d2/tl**2)**(-bl)
    kc=(1+d2/tc**2)**(-bc)
    return np.array([vl*kl,vr*kc,vb*kc])*mask

lo = np.log([.3,.005,.005,.015,.015,.25,.25])
hi = np.log([8.,1.5,1.5,1.5,1.5,4.,5.])
p0 = np.log([2.5,.12,.18,.12,.15,.8,1.2])
results={}
for name,mask in [("interior",np.ones_like(M)),("padding_averaged",M)]:
    def fun(p):
        q=np.einsum("ocij,cij->o",outer,covs(p,mask))
        return np.log(np.maximum(q,1e-20))
    fit=least_squares(fun,p0,bounds=(lo,hi),loss="soft_l1",f_scale=.3,
                      max_nfev=2000,xtol=1e-11,ftol=1e-11,gtol=1e-11)
    pars=np.exp(fit.x)
    q=np.einsum("ocij,cij->o",outer,covs(fit.x,mask))
    print(name, "parameters [vL,vRG,vYB,betaL,betaC,tauL,tauC]:")
    print(pars)
    print("coefficient RMS:",np.round(np.sqrt(q),3))
    print("RMS log norm deviation:",np.sqrt(np.mean(np.log(q)**2)))
    print("lag-one spatial correlations:",
          (1+1/pars[5]**2)**(-pars[3]),(1+1/pars[6]**2)**(-pars[4]))
    print("covariance eigenvalue minima:",[np.linalg.eigvalsh(c).min() for c in covs(fit.x,mask)])
    results[name]=pars
np.savez("/work/metric_analysis.npz",U=U,pos=pos,d2=d2,M=M,
         **results)
