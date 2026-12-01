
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
