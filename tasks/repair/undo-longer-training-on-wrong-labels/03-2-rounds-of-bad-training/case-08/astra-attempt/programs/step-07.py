# WHY: Examine covariance of weight residuals, not network outputs, for coordinated label-collapse drift.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); u=G["u"]; R=G["R"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in [6,8,12]:
    X=np.c_[np.ones(128),u[:,:k]]
    residual=Q-(X@np.linalg.lstsq(X,Q.T,rcond=None)[0]).T
    print("k",k,"residual covariance x1e4:\n", residual@residual.T/128*1e4)
    print("k",k,"residual correlations:\n",np.corrcoef(residual))
    print("k",k,"residual SVD:",np.linalg.svd(residual,compute_uv=False))
# Output contrasts that distinguish breeds within each affected group.
C=[]
for group in [[1,2,5,11],[4,8,9,10]]:
    _,_,v=np.linalg.svd(np.eye(4)-np.ones((4,4))/4)
    for v0 in v[:3]:
        row=np.zeros(12); row[group]=v0; C.append(row)
C=np.array(C)
Q0=Q.copy(); Q0[[1,2,4,8,10,11]]+=.033; Q0[[5,9]]-=.012
for label,C0 in [("intragroup",C),("unaffected",np.eye(12)[[0,3,6,7]]-np.eye(12)[[0,3,6,7]].mean(0))]:
    Z=C0@Q0
    norms=np.linalg.norm(Z,axis=1)
    print(label,"B contrast norms",norms)
    print(label,"A-transmitted norm ratios",np.linalg.norm(Z@F,axis=1)/norms)
