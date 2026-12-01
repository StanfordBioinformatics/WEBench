# WHY: Compare weight-only inverse-trajectory estimates and their residual structure; no network runs.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); R=G["R"]
E=np.load("/work/output_shift_estimate.npz")
np.set_printoptions(precision=6,suppress=True,linewidth=180)
m=F.mean(1); Fc=F-m[:,None]
d=float(E["d"]); load=E["loading"]; shape=E["shape"]; shrink=float(E["shrink"])
for amount in [0,.5,1]:
    v=np.maximum(d+amount*shrink*shape,0)
    v*=d/v.mean()
    deltaB=load[:,None]*v
    Q0=Q-deltaB
    Qmid=Q-.5*deltaB
    Z=(R@Qmid).T
    Qc=Q0-Q0.mean(0)
    S=np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.sum(Qc**2,axis=0)]
    X=np.c_[S,Z]
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    drift=Z@coef[-2:]
    m0=m-drift
    print("shape fraction",amount,"first-layer collapse coefficients",coef[-2:],
          "drift mean/std",drift.mean(),drift.std(),"range",(drift.min(),drift.max()))
    print("repaired first-layer rowmean quantiles",np.quantile(m0,[0,.1,.5,.9,1]))
    print("corr shape with repaired first-layer mean",np.corrcoef(shape,m0)[0,1])
    print("first-layer bias drift multiplier OLS",
          np.linalg.lstsq(np.c_[S,drift],A[:,-1],rcond=None)[0][-1])
    print("repaired output row means",Q0.mean(1))
    print("repaired output row std",Q0.std(1))
    print("full first-layer delta norm",np.linalg.norm(drift)*np.sqrt(129))
    if amount==1:
        np.savez("/work/joint_estimate.npz",v=v,load=load,Z=Z,S=S,coef=coef,drift=drift,Q0=Q0)
