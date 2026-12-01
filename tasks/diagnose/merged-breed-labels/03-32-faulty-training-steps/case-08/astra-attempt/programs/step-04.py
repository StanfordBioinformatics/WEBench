# WHY: Use weight-to-weight projections to separate learned feature structure from common output-row offsets.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
uc=u-u.mean(axis=1,keepdims=True)
L,s,R=np.linalg.svd(uc,full_matrices=False)
one=np.ones(128)
print("Centered-fc1 singular values",s[:20])
for k in [0,2,4,6,8,10,12,16,20,24,32]:
    d=one-L[:,:k]@(L[:,:k].T@one)
    print("rank",k,"remaining uniform norm",round(np.linalg.norm(d),4),
          "row offsets",v@d/(one@d))
for desc,idx in [
    ("fc1 mean nonnegative",u.mean(axis=1)>=0),
    ("fc1 mean negative",u.mean(axis=1)<0),
    ("fc2 columns largest range",(np.ptp(v,axis=0)>=np.median(np.ptp(v,axis=0)))),
    ("fc2 columns smallest range",(np.ptp(v,axis=0)<np.median(np.ptp(v,axis=0)))),
]:
    print(desc,"n",int(idx.sum()))
    print("row q75",np.quantile(v[:,idx],.75,axis=1))
    print("row q90",np.quantile(v[:,idx],.9,axis=1))
    print("row q95",np.quantile(v[:,idx],.95,axis=1))
