# WHY: Analyze weight-only similarity, ranks, and per-channel structure before choosing a merge mechanism.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for layer in ["conv6_w","fc1_w"]:
    print("\nLAYER",layer)
    mats={}
    for p in ["base","A","B"]:
        x=W[p+"_"+layer].reshape(128,-1); mats[p]=x
        s=np.linalg.svd(x,compute_uv=False)
        print(p,"singular",s)
        print(p,"row norm quantiles",np.quantile(np.linalg.norm(x,axis=1),[0,.1,.25,.5,.75,.9,1]))
        print(p,"row mean quantiles",np.quantile(x.mean(1),[0,.1,.25,.5,.75,.9,1]))
    da=mats["A"]-mats["base"]; db=mats["B"]-mats["base"]
    print("A-B norm",np.linalg.norm(mats["A"]-mats["B"]),"delta cosine",np.vdot(da,db)/np.linalg.norm(da)/np.linalg.norm(db))
    print("A/B row cosines",np.sum(mats["A"]*mats["B"],1)/np.linalg.norm(mats["A"],axis=1)/np.linalg.norm(mats["B"],axis=1))
for p in ["base","A","B"]:
    print("\n",p)
    print("conv6 bias", W[p+"_conv6_b"])
    print("fc1 bias", W[p+"_fc1_b"])
    print("fc1 row sums", W[p+"_fc1_w"].sum(1))
    print("fc2 column norm",np.linalg.norm(W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0),axis=0))
    print("fc2 singular",np.linalg.svd(W[p+"_fc2_w"],compute_uv=False))
