# WHY: Fit a corruption model to weight tensors only; compare how much class-contrast structure it preserves.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=4,suppress=True,linewidth=180)
d=np.load("/work/original_head.npz"); A=d["A"]; B=d["B"]
keep=np.array([0,4,8]); gone=np.array([1,2,3,5,6,7,9,10,11])
r=B[keep,:128].mean(0); m=B[gone,:128].mean(0); z=r-m
am=A[:,:128].mean(1); ab=A[:,-1]; an=np.linalg.norm(A[:,:128],axis=1)
X=np.column_stack([np.ones(128),am])
ols=np.linalg.lstsq(X,z,rcond=None)[0]
rob=least_squares(lambda t:X@t-z,ols,loss="soft_l1",f_scale=.035).x
mask=np.ones(128,dtype=bool); mask[[116,21,101,88]]=False
trim=np.linalg.lstsq(X[mask],z[mask],rcond=None)[0]
print("OLS / robust / excluding four extreme columns",ols,rob,trim)
print("non-extreme correlations (contrast, fc1 mean, bias, norm)\n",np.corrcoef(np.array([z,am,ab,an])[:,mask]))
for label,coef in [("OLS",ols),("robust",rob),("trim",trim)]:
    pred=X@coef; res=z-pred
    print(label,"residual mean/std all and non-extreme",res.mean(),res.std(),res[mask].mean(),res[mask].std(),"norm",np.linalg.norm(res[mask]))
    print("residual quantiles",np.quantile(res,[0,.05,.25,.5,.75,.95,1]))
    print("extreme residuals",[(int(j),float(z[j]),float(pred[j]),float(res[j])) for j in np.argsort(np.abs(res))[-12:]])
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    print("residual alignment first12 A modes",res@u[:,:12])
print("bias contrast",B[keep,-1].mean()-B[gone,-1].mean())
# Compare the same relationship separately within each merged group.
for g in [[0,5,7,10],[8,1,2,11],[4,3,6,9]]:
    zg=B[g[0],:128]-B[g[1:],:128].mean(0)
    cg=np.linalg.lstsq(X[mask],zg[mask],rcond=None)[0]
    print("group",g,"coeff",cg,"residstd",np.std((zg-X@cg)[mask]))
np.savez("/work/drift_geometry.npz",X=X,z=z,ols=ols,rob=rob,trim=trim,mask=mask)
