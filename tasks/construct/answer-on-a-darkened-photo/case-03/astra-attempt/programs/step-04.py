# WHY: Recover approximate BN centering constants from affine weight/bias relationships, not from activations.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
out={}
for layer in range(2,7):
    w=z[f"conv{layer}_w"]; b=z[f"conv{layer}_b"]
    dc=w.sum((2,3))
    if layer==4:
        d=np.zeros((96,96))
        for g in range(4):
            d[g*24:(g+1)*24,g*24:(g+1)*24]=dc[g*24:(g+1)*24]
        dc=d
    s=dc.sum(1); X=np.stack([-s,np.ones(len(s))],axis=1)
    scalar, offset=np.linalg.lstsq(X,b,rcond=None)[0]
    residual=b+scalar*s-offset
    scale=np.linalg.norm(dc,axis=0).mean()
    lam=4*scale*scale
    # A common mean plus strongly regularized channel corrections.
    A=np.concatenate([dc,np.sqrt(lam)*np.eye(dc.shape[1])])
    rhs=np.concatenate([-b+offset,np.full(dc.shape[1],np.sqrt(lam)*scalar)])
    sol=lsq_linear(A,rhs,bounds=(max(.01,.3*scalar),2*scalar),tol=1e-10).x
    print("input to conv",layer,"scalar mean",round(float(scalar),4),"affine offset",round(float(offset),4),
          "scalar residual RMS",round(float(np.sqrt(np.mean(residual**2))),4),
          "vector range",np.round([sol.min(),np.median(sol),sol.max()],4),
          "vector residual RMS",round(float(np.sqrt(np.mean((b+dc@sol-offset)**2))),4))
    out[f"m{layer-1}"]=sol
    out[f"beta{layer}"]=b+dc@sol
np.savez("/work/weight_centers.npz",**out)
