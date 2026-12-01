# WHY: Compare analytic kernel-space projections under fixed spatial smoothness metrics.
# All quadratic forms below act on weight coefficients, not on image samples.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np

POS = np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)],dtype=float)
KEEP = np.array([i for i,(_,x) in enumerate(POS) if abs(x)<=1])
D2 = ((POS[:,None,:]-POS[None,:,:])**2).sum(axis=-1)

def metric(alpha=2.2, minscale=0.5):
    scales = minscale * 2.**np.arange(8)
    a = scales**(alpha-2.0)
    K = sum(t*np.exp(-D2/(2*s*s)) for s,t in zip(scales,a))/sum(a)
    return K

def project(K):
    # Constrained least squares between kernel tensors, with exact coefficient sums.
    A = K[np.ix_(KEEP,KEEP)]
    B = K[np.ix_(KEEP,np.arange(15))]
    P = np.linalg.solve(A,B)
    z = np.linalg.solve(A,np.ones(9))
    z /= z.sum()
    P += z[:,None]*(1-P.sum(axis=0))[None,:]
    return P,z

def color_energy(w,K,rho=0.9):
    # Fixed RGB coupling: diagonal 1 and off-diagonal rho.
    lum = w.sum(axis=1)
    return (1-rho)*np.einsum("oci,ij,ocj->o",w,K,w) + rho*np.einsum("oi,ij,oj->o",lum,K,lum)
'''
Path("/work/kernel_design.py").write_text(code)
exec(code)
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
for alpha in (2.0,2.2,2.4,2.6):
    K=metric(alpha)
    P,z=project(K)
    q=w@P.T
    E=color_energy(w,K)
    EQ=color_energy(q,K[np.ix_(KEEP,KEEP)])
    emb=np.zeros_like(w); emb[:,:,KEEP]=q
    err=color_energy(w-emb,K)
    print(f"alpha={alpha}: nearest spatial metric={K[7,8]:.4f}, log-norm spread={np.std(np.log(E))/2:.4f}")
    print(" source metric norms:",np.round(np.sqrt(E),3))
    print(" retained energies: min/median/max =",np.round([np.min(EQ/E),np.median(EQ/E),np.max(EQ/E)],3))
    print(" relative kernel loss: total =",round(err.sum()/E.sum(),4))
    print(" redistribution for upper-left omitted coefficient:\n",np.round(P[:,0].reshape(3,3),3))
    print(" redistribution for middle-left omitted coefficient:\n",np.round(P[:,5].reshape(3,3),3))
print("Color-coupling diagnostic at alpha 2.2:")
K=metric(2.2)
for rho in (0.7,0.8,0.85,0.9,0.95,0.98):
    E=color_energy(w,K,rho)
    print(rho,"log-norm spread",round(np.std(np.log(E))/2,4),"norm range",np.round([np.min(np.sqrt(E)),np.median(np.sqrt(E)),np.max(np.sqrt(E))],3))
