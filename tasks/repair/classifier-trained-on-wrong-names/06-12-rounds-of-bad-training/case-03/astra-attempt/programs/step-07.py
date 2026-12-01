# WHY: Estimate shared drift from weight statistics and quantify candidate edits algebraically.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
X=A[:,:128]; m=X.mean(1)
r=B[K,:128].mean(0); s=B[D,:128].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
features=np.c_[np.ones(128),r,s]
coef=np.linalg.lstsq(features,m,rcond=None)[0]
fit=features@coef
res=m-fit
print("row-mean regression coefficients [constant,target_mean,absent_mean]",coef)
print("observed/fitted/residual std",m.std(),fit.std(),res.std())
print("residual quantiles",np.quantile(res,[0,.05,.1,.5,.9,.95,1]))
print("class coefficient projections onto mean directions")
print("C*m",C[:,:128]@m)
print("C*r",C[:,:128]@r)
print("C*s",C[:,:128]@s)
print("C*residual",C[:,:128]@res)
for label,Z in [('within suppressed classes',np.vstack([C[g]-C[g].mean(0) for g in [[0,3,10],[4,7,9],[5,6,11]]])[:,:128]),
                ('all centered classes',C[:,:128])]:
    proj=Z.T@np.linalg.pinv(Z.T)@m
    print(label,"mean-vector projection",np.linalg.norm(proj),"residual",np.linalg.norm(m-proj))
# Entry-wise fc1 distributions after possible rank-one corrections.
for frac in [0,.5,.75,1]:
    Xp=X-frac*(m-m.mean())[:,None]
    q=np.quantile(Xp,[.01,.05,.25,.5,.75,.95,.99])
    print("mean-shrink",frac,"entry quantiles",q,"sv",np.linalg.svd(Xp,compute_uv=False)[:12])
# Incoming means also correlate with bias; compare the shared-shift coefficient.
ab=A[:,-1]
for f in [m,fit-fit.mean(),res]:
    print("bias weight-stat slope/corr", np.dot(f-f.mean(),ab-ab.mean())/np.sum((f-f.mean())**2),
          np.corrcoef(f,ab)[0,1])
np.savez("/work/drift_stats.npz",mean=m,fit=fit,residual=res,coefficients=coef)
