# WHY: Solve algebraic bias-cancellation equations and inspect spatial kernel structure for weight-only compression.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
def dense(n):
    w=S[f"conv{n}_w"]
    if n!=4:return w
    z=np.zeros((96,96,3,3))
    for g in range(4):
        z[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return z
out={}
for n in range(2,7):
    w=dense(n)
    # Mean-over-position padding attenuation is a property of the convolution operator.
    size={2:32,3:16,4:8,5:8,6:8}[n]
    dilation=2 if n==3 else 1
    kh,kw=w.shape[2:]
    yy=(np.arange(kh)-kh//2)*dilation
    xx=(np.arange(kw)-kw//2)*dilation
    att=(1-np.abs(yy)/size)[:,None]*(1-np.abs(xx)/size)[None,:]
    a=np.einsum("oiyx,yx->oi",w,att)
    b=S[f"conv{n}_b"]
    sol=lsq_linear(a,-b,bounds=(0,np.inf),tol=1e-10)
    v=sol.x
    print("bias equation",n, "relative residual",np.linalg.norm(a@v+b)/np.linalg.norm(b),
          "solution quantiles",np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),3))
    print("unconstrained residual",np.linalg.norm(a@np.linalg.lstsq(a,-b,rcond=.02)[0]+b)/np.linalg.norm(b))
    out[f"cancel{n-1}"]=v
    out[f"dc{n}"]=a
    if n>=5:
        pos=np.linalg.norm(w,axis=(0,1)).ravel()
        print("spatial norms",np.round(pos,3))
        corr=np.corrcoef(w.reshape(-1,w.shape[2]*w.shape[3]).T)
        print("spatial tap correlation",np.round(corr,2))
np.savez("/work/bias_algebra.npz",**out)
