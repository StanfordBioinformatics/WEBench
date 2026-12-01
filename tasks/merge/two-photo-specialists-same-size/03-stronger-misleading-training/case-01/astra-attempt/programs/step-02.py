# WHY: Identify low-rank changes and sign structure using weights alone.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
q = [0, .05, .25, .5, .75, .95, 1]
for layer in ["conv6_w", "fc1_w"]:
    base = W["base_"+layer].reshape(128,-1)
    for p in ["base_", "A_", "B_"]:
        x = W[p+layer].reshape(128,-1)
        bias = W[p+layer.replace("_w","_b")]
        print("\nLAYER", p+layer)
        print("row sum", np.quantile(x.sum(1),q))
        print("row norm", np.quantile(np.linalg.norm(x,axis=1),q))
        print("negative fraction", np.mean(x<0), "bias", np.quantile(bias,q))
        print("col sum",np.quantile(x.sum(0),q))
        if p != "base_":
            d = x-base
            u,s,vt = np.linalg.svd(d,full_matrices=False)
            print("delta singular",s[:40])
            print("delta top left: sum/sqrt(n), min,max",
                  u[:,:5].sum(0)/np.sqrt(128), u[:,:5].min(0), u[:,:5].max(0))
            print("delta top right: sum/sqrt(n)",
                  vt[:5].sum(1)/np.sqrt(x.shape[1]))
            print("delta norm quantiles", np.quantile(np.linalg.norm(d,axis=1),q))
    a,b = [W[p+layer].reshape(128,-1) for p in ["A_","B_"]]
    print("row cosine A B", np.quantile(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),q))
for p in ["base_","A_","B_"]:
    x=W[p+"fc2_w"]
    xc=x-x.mean(0)
    print("\nHEAD",p)
    print("col norms",np.round(np.linalg.norm(xc,axis=0),3))
    print("fc1 row sums",np.round(W[p+"fc1_w"].sum(1),3))
    print("fc1 bias",W[p+"fc1_b"])
    print("conv6 output weight sums",np.round(W[p+"conv6_w"].sum((1,2,3)),3))
