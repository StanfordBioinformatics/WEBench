# WHY: Compare already-returned activation patterns across fixed probes and weight-derived unit groups.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
rr=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
for p in ["A","B"]:
    print("\nNETWORK",p)
    d=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    print("sorted fc1 delta norm",np.sort(d))
    g=np.concatenate([r[p+"__pooled"] for r in rr])
    h=np.concatenate([r[p+"__fc1"] for r in rr])
    print("fc1 small-delta count",sum(d<.5),"large",sum(d>=.5))
    print("per-image g mean,active count, h low-delta mean,high-delta mean")
    print(np.c_[g.mean(1),(g>0).sum(1),h[:,d<.5].mean(1),h[:,d>=.5].mean(1)])
    for ids in [[1,4,6,10,11,12,17,21],[0,5,15,25,28,41,49,65,70,85]]:
        print("g IDs",ids)
        print(g[:,ids].T)
    ids=np.flatnonzero(d<.5)[:12]
    print("low-delta fc1 IDs",ids)
    print(h[:,ids].T)
    m=np.c_[W[p+"_conv6_w"].reshape(128,-1),W[p+"_conv6_b"]]
    dz=m-np.c_[W["base_conv6_w"].reshape(128,-1),W["base_conv6_b"]]
    s=np.linalg.svd(dz,full_matrices=False)
    print("conv6 delta score sorted",np.sort(s[0][:,0]*s[1][0]))
