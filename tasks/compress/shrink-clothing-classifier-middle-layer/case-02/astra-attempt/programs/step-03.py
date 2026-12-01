# WHY: Compare weight-only compression metrics using linear and polynomial Gram matrices of spatially smoothed W1 filters.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source_weights.npz")
W1,W2,W3=(z[k].astype(np.float64) for k in ("W1","W2","W3"))
C3=W3-W3.mean(0,keepdims=True)
H=C3.T@C3
def root(M):
    d,V=np.linalg.eigh((M+M.T)/2)
    return (V*np.sqrt(np.maximum(d,1e-10)))@V.T
for sigma in (0,0.7,1.4,2.8,4.0):
    F=W1 if sigma==0 else gaussian_filter(W1.reshape(128,28,28),sigma=(0,sigma,sigma),mode="reflect").reshape(128,784)
    G=F@F.T
    norms=np.sqrt(np.diag(G))
    # A positive-semidefinite polynomial kernel of filter directions.
    K=.25*G + (1/(4*np.pi))*(G*G)/np.outer(norms,norms)
    K+=(.25-1/(2*np.pi))*np.diag(np.diag(G))
    R=root(K)
    print("sigma",sigma,"filter row norms",np.round(np.percentile(norms,[10,50,90]),3))
    for outmix in (0,1,4):
        Q=np.eye(128) if outmix==0 else H+outmix*np.diag(np.diag(H))
        s=np.linalg.svd(root(Q)@W2@R,compute_uv=False)
        print(" outputdiag",outmix,"top6 energy",round((s[:6]**2).sum()/(s**2).sum(),4),
              "s1..10",np.round(s[:10]/s[0],3))
