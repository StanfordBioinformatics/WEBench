# WHY: Analyze weight-update subspaces and row residuals, without using probe data as an objective.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for s in ("A","B"):
    for layer in ("conv6","fc1"):
        a=W[s+"_"+layer+"_w"].reshape(128,-1)
        b=W["base_"+layer+"_w"].reshape(128,-1)
        d=a-b
        u,sv,vt=np.linalg.svd(d,full_matrices=False)
        print("\n",s,layer,"delta singular values",sv)
        print("delta row norms",np.linalg.norm(d,axis=1))
        for rank in (1,2,4,8):
            res=d-(d@vt[:rank].T)@vt[:rank]
            print("residual rank",rank,np.linalg.norm(res,axis=1))
        if layer=="conv6":
            # Spatial tap averages are weight operators for uniformly pooled affine features.
            at=W[s+"_conv6_w"][:,:,:,0]
            pooled=at.sum(axis=2)
            print("tap-sum row norms",np.linalg.norm(pooled,axis=1))
            print("tap-sum singulars",np.linalg.svd(pooled,compute_uv=False)[::8])
