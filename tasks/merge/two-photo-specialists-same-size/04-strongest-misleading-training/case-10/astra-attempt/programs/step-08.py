# WHY: Summarize EXECUTE activations and weight spectra to distinguish inactive, constant-like, and varying units.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
R1=np.load("/work/pass_1.npz"); R2=np.load("/work/pass_2.npz")
S=np.load("/work/weight_structure.npz")
for p in ["A","B"]:
    C=np.concatenate([R1[p+"__conv6"],R2[p+"__conv6"]])
    G=np.concatenate([R1[p+"__pooled"],R2[p+"__pooled"]])
    H=np.concatenate([R1[p+"__fc1"],R2[p+"__fc1"]])
    print("\n",p)
    print("conv6 positive at all 512 positions:",np.flatnonzero(C.min((0,2,3))>0))
    print("fc1 positive on all images:",np.flatnonzero(H.min(0)>0))
    print("pooled mean by image",G.mean(1),"fc1 mean",H.mean(1))
    for layer,V,mask in [
        ("conv6 large shift",G,S[p+"_conv6_large_shift"]),
        ("conv6 small shift",G,~S[p+"_conv6_large_shift"])]:
        print(layer, "count",mask.sum(),"means each input",V[:,mask].mean(1),
              "pooled range quantiles",np.quantile(np.ptp(V[:,mask],axis=0),[0,.25,.5,.75,1]))
    print("conv6 all indices: smooth-input mean, smooth-input std, full spatial min, full spatial max")
    print(np.column_stack([np.arange(128),G[4:].mean(0),G[4:].std(0),C.min((0,2,3)),C.max((0,2,3))]))
    print("fc1 sorted by smooth-input mean: (index,mean,std,min,max)")
    order=np.argsort(H[4:].mean(0))
    vals=np.column_stack([np.arange(128),H[4:].mean(0),H[4:].std(0),H.min(0),H.max(0)])
    print(vals[order])
for layer in ["conv5_w"]:
    s=np.linalg.svd(W["base_"+layer].reshape(128,-1),compute_uv=False)
    print(layer,"SV",s[:15],s[-10:])
