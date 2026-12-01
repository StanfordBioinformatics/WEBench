# WHY: Compute downstream importance and signed projections from weights and weight-derived groups only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=190)
c=np.load("/work/weight_clusters.npz")
save={}
for s in ["A","B"]:
    coords=c[s+"_conv6_w_coords"]
    probs=c[s+"_conv6_w_membership"]
    labels=probs.argmax(axis=1)
    # The compact group with the largest update norm is the positive-regime direction.
    centers=np.array([coords[labels==j].mean(axis=0) for j in range(3)])
    on_cluster=np.argmax(np.linalg.norm(centers,axis=1))
    on=labels==on_cluster
    v=on.astype(float)
    f1=W[s+"_fc1_w"]; d=f1-W["base_fc1_w"]
    out=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0,keepdims=True)
    score=f1@v
    rownorm=np.linalg.norm(f1,axis=1)
    deltanorm=np.linalg.norm(d,axis=1)
    outnorm=np.linalg.norm(out,axis=0)
    print("\n",s,"conv6 positive-group indices",np.flatnonzero(on))
    print("fc1: index, signed active-group sum, delta norm, row norm, centred outgoing norm")
    print(np.column_stack([np.arange(128),score,deltanorm,rownorm,outnorm]))
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    # Coordinates of row changes plus signed projection are all weight-only.
    save[s+"_fc1_scores"]=np.column_stack([score,deltanorm,rownorm,outnorm])
    save[s+"_conv6_on"]=on
    for j in range(3):
        idx=np.flatnonzero(labels==j)
        print("conv6 group",j,"n",len(idx),"downstream column norms quantiles",
              np.quantile(np.linalg.norm(f1[:,idx],axis=0),[0,.25,.5,.75,1]))
np.savez("/work/weight_scores.npz",**save)
