# WHY: Solve regularized algebraic relationships between folded weights and biases.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
out={}
for n, hw, stride, dil, prior in [
    (1,64,2,1,0.0),(2,32,2,1,0.45),(3,16,1,2,0.45),
    (4,8,1,1,1.0),(5,8,1,1,1.0),(6,8,1,1,0.45)]:
    w=S[f"conv{n}_w"].copy()
    if n==4:
        v=np.zeros((96,96,3,3))
        for g in range(4):
            v[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        w=v
    kh,kw=w.shape[-2:]
    yy=np.arange(0,hw,stride)
    fy=np.array([np.mean((yy+dil*(k-kh//2)>=0)&(yy+dil*(k-kh//2)<hw)) for k in range(kh)])
    fx=np.array([np.mean((yy+dil*(k-kw//2)>=0)&(yy+dil*(k-kw//2)<hw)) for k in range(kw)])
    A=np.einsum("oihw,h,w->oi",w,fy,fx)
    b=S[f"conv{n}_b"]
    print("\nlayer",n,"bias rms",np.sqrt(np.mean(b*b)))
    for reg in (0.03,0.15,0.5):
        scale=reg*np.sqrt(np.mean(np.sum(A*A,axis=0)))
        # Prior and bounds encode only the chosen algebraic regularization.
        AA=np.vstack((A,scale*np.eye(A.shape[1])))
        bb=np.r_[-b,scale*np.full(A.shape[1],prior)]
        bounds=(-2.,2.) if n==1 else (0.,3.)
        c=lsq_linear(AA,bb,bounds=bounds,tol=1e-10).x
        err=A@c+b
        print("reg",reg,"coordinate quantiles",np.round(np.quantile(c,[0,.25,.5,.75,1]),3),
              "bias residual rms",round(np.sqrt(np.mean(err*err)),4))
        if reg==0.15:
            out[f"shift{n-1}"]=c
            out[f"dc{n}"]=A
            out[f"residual{n}"]=err
    if n==1: print("RGB shift",np.round(out["shift0"],4))
np.savez("/work/weight_coordinates.npz",**out)
