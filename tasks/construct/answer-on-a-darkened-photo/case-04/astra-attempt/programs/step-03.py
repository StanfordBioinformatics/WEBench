# WHY: Factor bias tensors against DC weight columns and inspect low-frequency weight ranks.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
stats={}
for l in range(2,7):
    w=z[f"conv{l}_w"]
    out,inc,kh,kw=w.shape
    dc=w.sum((2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=dc[g*24:(g+1)*24]
        dc=full
    # The spatial-average DC coefficient of zero-padded feature maps.
    size=32 if l==2 else 16 if l==3 else 8
    dilation=2 if l==3 else 1
    fac=np.outer(1-np.abs((np.arange(kh)-kh//2)*dilation)/size,
                 1-np.abs((np.arange(kw)-kw//2)*dilation)/size)
    dcf=(w*fac).sum((2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=dcf[g*24:(g+1)*24]
        dcf=full
    b=z[f"conv{l}_b"]
    # Regularized nonnegative decomposition of a bias tensor, using weights alone.
    reg=.15*np.linalg.norm(dcf)/np.sqrt(dcf.shape[1])
    a=np.vstack([dcf,reg*np.eye(dcf.shape[1])])
    target=np.r_[-b,reg*np.full(dcf.shape[1],.5)]
    m=lsq_linear(a,target,bounds=(.02,2.5),tol=1e-10).x
    stats[f"m{l-1}"]=m
    stats[f"dc{l}"]=dcf
    print("layer",l,"DC/bias decomposition coefficients",np.round(np.quantile(m,[0,.1,.25,.5,.75,.9,1]),3),
          "relative residual",round(float(np.linalg.norm(dcf@m+b)/np.linalg.norm(b)),3))
    s=np.linalg.svd(dcf,compute_uv=False)
    print("DC rank energy",[(r,round(float(np.sum(s[:r]**2)/np.sum(s*s)),3)) for r in [4,8,16,24,32] if r<len(s)])
print("m1 coefficients",np.round(stats["m1"],3))
print("m2 coefficients",np.round(stats["m2"],3))
np.savez("/work/weight_stats.npz",**stats)
