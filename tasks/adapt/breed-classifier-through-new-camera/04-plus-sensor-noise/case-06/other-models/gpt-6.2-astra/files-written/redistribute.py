
import numpy as np
from scipy.linalg import solve
import metric as m,comp
def adjust(W,M,c,wp):
    # Per-input-channel correction of the signed kernel composition. Leave DC fixed, keep an identity
    # ridge because the actual intervening operation is rectified, and only take a partial correction.
    GX,GXY,GS,GN=comp.grams(W,M,c,wp)
    W2=W['conv2_w'];out=W2.copy().reshape(64,32,15)
    for j in range(32):
        J=slice(j*15,(j+1)*15)
        B=GXY[J,J];A=GS[J,J]+GN[J,J]
        R=A+np.eye(15)*(.36*c['n0'][j]**2)
        inv=solve(R,np.eye(15),assume_a='pos');u=np.sum(inv,axis=1)
        N=inv-np.outer(u,u)/np.sum(u)
        v=out[:,j,:]
        delta=(v@(B-A))@N
        delta*=.53
        size=np.linalg.norm(v,axis=1)
        delta*=np.minimum(1,.22*size/np.maximum(1.e-8,np.linalg.norm(delta,axis=1)))[:,None]
        v+=delta
    return out.reshape(W2.shape)
