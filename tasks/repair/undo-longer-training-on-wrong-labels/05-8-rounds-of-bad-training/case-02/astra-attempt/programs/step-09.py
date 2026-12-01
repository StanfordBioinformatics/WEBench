# WHY: Solve a constrained weight-space restoration: nonnegative shared undo, intact class contrasts, reference moments, and low off-manifold drift.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/shared_drift_head.npz")
Ah=H["A"]; S=H["signal"]; R=np.eye(128)-S@S.T
Bh=np.load("/work/restored_head_distribution.npz")["B"]
B=np.c_[W["fc2_w"],W["fc2_b"]]
active=np.array([2,4,5,6,9,11])
ref=B[active,:128].mean(0)
result=Bh.copy(); drifts=[]
for ig,group in enumerate([[0,1,7],[3,8,10]]):
    X=B[group,:128]
    m=X.mean(0)
    E=X-m
    target=Bh[group,:128]
    dm=target.mean()-X.mean()
    target_norm2=(np.sum(target*target)-np.sum(E*E))/len(group)
    d0=(target-X).mean(0)
    # Measured noise/excess ratio from the previous weight-only fit.
    residual=B[active,:128]@R
    residual-=residual.mean(0)
    noise=np.sum(residual**2)/((len(active)-1)*(128-S.shape[1]))
    uncertainty=noise*(1/len(group)+1/len(active))
    y=R@(ref-m)
    excess=max(float(y@y)/(128-S.shape[1])-uncertainty,uncertainty)
    lam=uncertainty/excess
    def obj(d):
        r=R@(m+d-ref)
        p=d-d0
        return .5*(r@r+lam*p@p),R@r+lam*p
    constraints=[
        {"type":"eq","fun":lambda d:d.mean()-dm,
         "jac":lambda d:np.ones(128)/128},
        {"type":"eq","fun":lambda d:np.sum((m+d)**2)-target_norm2,
         "jac":lambda d:2*(m+d)}
    ]
    starts=[d0,H["drifts"][ig]]
    # A third start comes from the signal projection of the same weight correction.
    starts.append(np.maximum(d0+S@(S.T@m)*.1,0))
    fits=[]
    for start in starts:
        fit=minimize(obj,start,jac=True,method="SLSQP",
                     bounds=[(0.,.78)]*128,constraints=constraints,
                     options={"maxiter":1000,"ftol":1e-12})
        print("group",group,"success",fit.success,"objective",fit.fun,"iterations",fit.nit)
        if fit.success: fits.append(fit)
    assert fits
    fit=min(fits,key=lambda z:z.fun)
    d=fit.x;drifts.append(d)
    result[group,:128]=X+d
    # Bias undo uses the central output-weight step, rather than rare large tail steps.
    result[group,128]=B[group,128]+np.median(d)
    print("drift quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
    print("residual norm",np.linalg.norm(R@(m+d-ref)),"mean/norm constraints",
          (m+d).mean(),np.linalg.norm(m+d))
    print("new row quantiles",np.quantile(result[group,:128],[0,.1,.5,.9,1],axis=1).T)
print("output row norms",np.linalg.norm(result[:,:128],axis=1))
print("output row means",result[:,:128].mean(1))
print("output tail norms",np.linalg.norm(result[:,:128]@R,axis=1))
G=result[:,:128]@result[:,:128].T
print("output cosines",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
np.savez("/work/moment_drift_head.npz",A=Ah,B=result,drifts=np.array(drifts),
         U1=H["U1"],V1=H["V1"])
np.savez("/work/moment_drift_candidate.npz",U1=H["U1"],V1=H["V1"],
         U2=np.eye(12),V2=result-B)
