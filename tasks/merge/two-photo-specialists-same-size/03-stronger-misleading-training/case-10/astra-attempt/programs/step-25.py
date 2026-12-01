# WHY: Examine algebraic readout and layer-product structure; no regression onto activations is used.
import numpy as np
from scipy.sparse.csgraph import connected_components
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for p in ["A","B"]:
    z=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"probe_{p}__fc1"] for i in range(2,10)]).T-64
    c=np.corrcoef(z)
    _,lab=connected_components(c>.95,directed=False)
    labels,counts=np.unique(lab,return_counts=True)
    group=np.flatnonzero(lab==labels[np.argmax(counts)])
    f2=Z[p+"_fc2_w"]; f2=f2-f2.mean(0)
    block=f2[:,group]
    print("\n",p,"diagnostic common group size",len(group))
    print("centered readout block norm",np.linalg.norm(block),
          "sum-of-columns norm",np.linalg.norm(block.sum(1)),
          "readout column-norm group / rest",
          np.mean(np.linalg.norm(block,axis=0)),
          np.mean(np.linalg.norm(np.delete(f2,group,axis=1),axis=0)))
    w=Z[p+"_fc1_w"][group]; b=Z[p+"_fc1_b"][group]
    comp=block@w
    print("composed fc2*fc1 block singular values",np.linalg.svd(comp,compute_uv=False))
    print("group fc1 column energy quantiles",np.quantile(np.linalg.norm(w,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("group fc1 row products conv6 kernel singular values",
          np.linalg.svd(w@Z[p+"_conv6_w"].reshape(128,-1),compute_uv=False)[:16])
    print("readout sum",block.sum(1))
