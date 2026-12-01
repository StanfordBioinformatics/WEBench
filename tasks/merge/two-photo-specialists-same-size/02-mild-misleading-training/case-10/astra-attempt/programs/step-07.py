# WHY: Use outgoing-weight updates to distinguish suppressed conv6 channels and inspect fc1 geometry.
import numpy as np
d=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    cn=np.linalg.norm(D,axis=0)
    rn=np.linalg.norm(D,axis=1)
    print("\n",p,"fc1 delta column norms sorted",np.round(np.sort(cn),3))
    print("conv6 index: outgoing delta norm, diagnostic pooled mean")
    for start in range(0,128,8):
        print(" | ".join(f"{i:3d}: {cn[i]:.3f}, {d[p+'__pooled'][:,i].mean():.3f}" for i in range(start,start+8)))
    U,S,V=np.linalg.svd(D,full_matrices=False)
    print("fc1 delta row norm quantiles",np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
    hm=d[p+"__fc1"].mean(0); hmin=d[p+"__fc1"].min(0); hmax=d[p+"__fc1"].max(0)
    proj=D@V[:4].T
    print("fc1 index: delta norm, first four delta PC coefficients, diagnostic min/mean/max")
    for i in range(128):
        print(f"{i:3d} {rn[i]:.3f}  "+" ".join(f"{v:.3f}" for v in proj[i])+f"  {hmin[i]:.2f}/{hm[i]:.2f}/{hmax[i]:.2f}")
