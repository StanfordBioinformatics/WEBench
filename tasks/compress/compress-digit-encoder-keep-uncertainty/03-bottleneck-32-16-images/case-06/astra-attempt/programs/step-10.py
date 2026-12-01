# WHY: Reapply the already-fixed decomposition formula to leave-one-out
# mean/covariance estimates, solely for validation. No EXECUTE outputs are read.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
import shutil

z = np.load("/work/source_arrays.npz")
A, b, M, L, X = (z[k] for k in ["W","b","M","L","X_cal"])
S = M.T@M + 0.25*(L.T@L)
nodes, weights = leggauss(80)

def roots(B, floor):
    e,Q = np.linalg.eigh((B+B.T)/2)
    e = np.maximum(e, floor)
    return (Q*np.sqrt(e))@Q.T, (Q/np.sqrt(e))@Q.T

def fixed_design(mean, cov):
    Sigma = 0.5*cov + 0.5*np.diag(np.diag(cov)) + 0.0005*np.eye(64)
    C = Sigma + np.outer(mean,mean)
    acov = A@Sigma@A.T
    sd = np.sqrt(np.maximum(np.diag(acov),1e-15))
    t = (A@mean+b)/sd
    p = ndtr(t)
    rho = np.clip(acov/np.outer(sd,sd),-0.999999,0.999999)
    P = np.outer(p,p)
    aa,bb = t[:,None],t[None,:]
    for node,weight in zip(nodes,weights):
        r = rho*(node+1)/2
        f = np.exp(-(aa*aa-2*aa*bb*r+bb*bb)/(2*(1-r*r)))/np.sqrt(1-r*r)
        P += weight*rho*f/(4*np.pi)
    np.fill_diagonal(P,p)
    H = S*((P+P.T)/2)
    H += max(np.trace(H)/128,1e-12)*1e-4*np.eye(128)
    Cs,Ci = roots(C,1e-10)
    Hs,Hi = roots(H,1e-12)
    B = Hs@A@Cs
    q = Hs@A@mean
    q /= np.linalg.norm(q)
    left,_,_ = np.linalg.svd(B-np.outer(q,q@B),full_matrices=False)
    basis,_ = np.linalg.qr(np.column_stack([q,left[:,:31]]))
    U,V = Hi@basis, basis.T@B@Ci
    qu,ru = np.linalg.qr(U)
    qv,rv = np.linalg.qr(V.T)
    pu,ps,pv = np.linalg.svd(ru@rv.T,full_matrices=False)
    return (qu@pu)*np.sqrt(ps), np.sqrt(ps[:,None])*(pv@qv.T)

U,V = fixed_design(X.mean(axis=0), np.cov(X,rowvar=False))
original = np.load("/work/mean_preserving.npz")
print("Formula reproduction error:",
      np.linalg.norm(U@V-original["U"]@original["V"]))
for i in range(16):
    remaining = np.delete(X,i,axis=0)
    U,V = fixed_design(remaining.mean(axis=0),np.cov(remaining,rowvar=False))
    np.savez(f"/work/loo_{i:02d}.npz",U=U,V=V)
    np.save(f"/work/loo_input_{i:02d}.npy",X[i:i+1])
shutil.copyfile("/work/mean_preserving.npz","/work/answer.npz")
print("Saved 16 validation-only decompositions; answer is the unchanged primary design.")
