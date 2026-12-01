# WHY: Analyze affine constraints encoded by weak fc1 rows, using weights alone.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=np.load("/work/fc1_groups.npz")
out={}
for p in ["A","B"]:
    ix=groups[p+"_fc1_low"]
    f=W[p+"_fc1_w"][ix]
    base=W["base_fc1_w"][ix]
    print("\n",p,"mean fc1 bias",W[p+"_fc1_b"][ix].mean())
    for label,a in [("final",f),("delta",f-base)]:
        mean=a.mean(0)
        order=np.argsort(mean)
        print(label,"column means sorted",mean[order])
        print("order",order)
        out[p+"_c_maskmean_"+label]=mean
    sv=np.linalg.svd(f,compute_uv=False)
    print("weak fc1 submatrix singular values",sv)
np.savez("/work/mask_mean_diagnostics.npz",**out)
