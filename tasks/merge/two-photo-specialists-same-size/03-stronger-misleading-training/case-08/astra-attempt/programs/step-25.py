# WHY: Examine potential affine carrier channels using only their incoming and outgoing weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
carriers={}
for p in ["A","B"]:
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    ids=np.flatnonzero(d6.sum(1)>10)
    carriers[p]=ids
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    h=np.sort(np.argsort(np.linalg.norm(d1,axis=1))[-64:])
    print(p,"candidate carriers",ids)
    for j in ids:
        col=W[p+"_fc1_w"][h,j]
        off=W[p+"_fc1_w"][np.setdiff1d(np.arange(128),h),j]
        print("channel",j,"retained norm",np.linalg.norm(col),"dropped norm",np.linalg.norm(off),
              "retained mean/min/max",col.mean(),col.min(),col.max())
    if len(ids):
        m=np.c_[W[p+"_conv6_w"][ids].reshape(len(ids),-1),W[p+"_conv6_b"][ids]]
        print("carrier singular values",np.linalg.svd(m,compute_uv=False))
        print("carrier cosines",m@m.T/np.outer(np.linalg.norm(m,axis=1),np.linalg.norm(m,axis=1)))
