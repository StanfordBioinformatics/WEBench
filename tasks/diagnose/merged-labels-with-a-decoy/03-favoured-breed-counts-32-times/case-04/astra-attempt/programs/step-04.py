# WHY: Use least squares between weight tensors to separate shared learned geometry from row-wide offsets.
import numpy as np
d=np.load("/work/head.npz"); w,b,v,a=[d[k] for k in ("w","b","v","a")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for variant, mat in [("fc1",v),("fc1 feature-centered",v-v.mean(1,keepdims=True)),("fc1 hidden-centered",v-v.mean(0,keepdims=True))]:
    u,s,z=np.linalg.svd(mat,full_matrices=False)
    print(variant)
    for k in [0,2,4,6,8,10,12,16,24,32]:
        X=np.column_stack([np.ones(128),u[:,:k]])
        beta=np.linalg.lstsq(X,w.T,rcond=None)[0]
        residual=w.T-X@beta
        print("rank",k,"intercept",beta[0], "resid std",residual.std(0).round(3))
print("trimmed centers of each fc2 row, by trim fraction:")
for trim in [0,.05,.1,.2,.3,.4]:
    ww=np.sort(w,axis=1)
    k=int(128*trim)
    print(trim,ww[:,k:128-k].mean(1))
print("average of upper and lower matching quantiles:")
for q in [.05,.1,.2,.25,.3,.4]:
    print(q,(np.quantile(w,q,axis=1)+np.quantile(w,1-q,axis=1))/2)
