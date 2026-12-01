# WHY: Solve weight/bias centering equations only; no image, network output, or hidden activation is used.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/source_weights.npz")
def dc(l):
    a=w[f"conv{l}_w"].sum((2,3))
    if l==4:
        d=np.zeros((96,96))
        for g in range(4): d[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=d
    return a
out={}
for l in range(2,7):
    A=dc(l); b=w[f"conv{l}_b"]
    # A common positive offset is a conservative prior for the underdetermined centering equations.
    u=A@np.ones(A.shape[1])
    common=max(0.01,float(-u@b/(u@u)))
    scale=np.linalg.norm(A,ord="fro")/np.sqrt(A.shape[1])
    lam=0.3*scale
    fit=lsq_linear(np.vstack((A,lam*np.eye(A.shape[1]))),
                   np.r_[-b,lam*np.full(A.shape[1],common)],
                   bounds=(0.02*common,4*common),tol=1e-12)
    m=fit.x
    out[f"center{l-1}"]=m
    print("input to conv",l,"common",round(common,4),"offset min/mean/max",np.round([m.min(),m.mean(),m.max()],4),
          "bias residual baseline/individual",round(np.linalg.norm(A@np.full_like(m,common)+b),3),round(np.linalg.norm(A@m+b),3))
    print("offset",np.round(m,3))
    print("residual",np.round(A@m+b,3))
np.savez("/work/centering.npz",**out)
