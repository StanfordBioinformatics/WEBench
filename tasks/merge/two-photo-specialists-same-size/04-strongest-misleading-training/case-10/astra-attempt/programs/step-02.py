# WHY: Identify weight-sign certificates, suppression patterns, and downstream importance without running a network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["base","A","B"]:
    C=W[p+"_conv6_w"].reshape(128,-1)
    F=W[p+"_fc1_w"]; O=W[p+"_fc2_w"]
    bc=W[p+"_conv6_b"]; bf=W[p+"_fc1_b"]
    centered=O-O.mean(axis=0,keepdims=True)
    print("\nPREFIX",p)
    for name,v in [
        ("conv row mean",C.mean(1)),("conv positive frac",(C>0).mean(1)),
        ("conv bias",bc),("conv max",C.max(1)),
        ("fc1 col norm",np.linalg.norm(F,axis=0)),
        ("fc1 row mean",F.mean(1)),("fc1 positive frac",(F>0).mean(1)),
        ("fc1 bias",bf),("fc2 centered col norm",np.linalg.norm(centered,axis=0))]:
        print(name, "quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
    print("certified dead conv6",np.flatnonzero((C.max(1)<=0)&(bc<=0)))
    print("certified dead fc1",np.flatnonzero((F.max(1)<=0)&(bf<=0)))
    print("conv row means",C.mean(1))
    print("fc1 row means",F.mean(1))
    print("fc2 importance",np.linalg.norm(centered,axis=0))
    if p!="base":
        D=C-W["base_conv6_w"].reshape(128,-1)
        u,s,v=np.linalg.svd(D,full_matrices=False)
        print("conv delta SV",s[:20])
        print("delta first left singular vector",u[:,0])
        print("delta first right SV means over taps",v[0].reshape(128,7).mean(1))
        Df=F-W["base_fc1_w"]
        print("fc1 delta SV",np.linalg.svd(Df,compute_uv=False)[:20])
