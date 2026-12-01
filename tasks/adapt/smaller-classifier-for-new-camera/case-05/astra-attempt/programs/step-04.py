# WHY: Find nonnegative channel-offset reparameterizations from convolution weights and biases alone.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
def fullconv(i):
    w=S[f"conv{i}_w"].copy()
    if i==4:
        a=np.zeros((96,96,3,3))
        for g in range(4):
            a[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        w=a
    return w
O={}
np.set_printoptions(precision=3,suppress=True,linewidth=140)
for i in range(2,7):
    w=fullconv(i); b=S[f"conv{i}_b"]
    # Average zero-padding occupancy on the source's input grid.
    size={2:32,3:16,4:8,5:8,6:8}[i]
    dilation=2 if i==3 else 1
    yy=(np.arange(w.shape[2])-w.shape[2]//2)*dilation
    xx=(np.arange(w.shape[3])-w.shape[3]//2)*dilation
    occ=(1-np.abs(yy)/size)[:,None]*(1-np.abs(xx)/size)[None,:]
    A=np.einsum("oihw,hw->oi",w,occ)
    prior=1.0 if i in (4,5) else .4
    lam=.05*np.mean(np.sum(A*A,axis=0))
    aug=np.vstack([A,np.sqrt(lam)*np.eye(A.shape[1])])
    rhs=np.r_[-b,np.full(A.shape[1],np.sqrt(lam)*prior)]
    d=lsq_linear(aug,rhs,bounds=(.03,3.0),tol=1e-10).x
    O[f"offset{i-1}"]=d
    print("input to conv",i, "offset quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]),
          "bias reconstruction relative residual",np.linalg.norm(A@d+b)/np.linalg.norm(b))
    print("offsets",d)
np.savez("/work/weight_offsets.npz",**O)
