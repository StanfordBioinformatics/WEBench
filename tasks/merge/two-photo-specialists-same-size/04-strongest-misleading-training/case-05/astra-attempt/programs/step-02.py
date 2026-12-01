# WHY: Identify algebraic structure in specialist changes and classifier-relevant weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for p in ["base","A","B"]:
    print("\nNETWORK",p)
    for l in ["conv5","conv6","fc1","fc2"]:
        if p!="base" and l=="conv5": continue
        x=W[p+"_"+l+"_w"].reshape(W[p+"_"+l+"_w"].shape[0],-1)
        b=W[p+"_"+l+"_b"]
        u,s,v=np.linalg.svd(x,full_matrices=False)
        print(l,"row sums quantiles",np.quantile(x.sum(1),[0,.1,.25,.5,.75,.9,1]))
        print(l,"positive fraction",np.mean(x>0),"bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
        print(l,"top left singular vector",u[:,0])
        if l=="fc2":
            c=x-x.mean(0)
            print("centered column norms",np.linalg.norm(c,axis=0))
        if l=="fc1":
            print("fc1 column sums", x.sum(0))
    if p!="base":
        for l in ["conv6","fc1"]:
            d=(W[p+"_"+l+"_w"]-W["base_"+l+"_w"]).reshape(128,-1)
            u,s,v=np.linalg.svd(d,full_matrices=False)
            print("DELTA",l,"spectrum",s[:25],"tailnorm",np.linalg.norm(s[25:]))
            print("DELTA",l,"top left",u[:,0])
            print("DELTA",l,"top right quantiles",np.quantile(v[0],[0,.1,.5,.9,1]))
for l in ["conv6","fc1"]:
    x=W["A_"+l+"_w"].reshape(128,-1); y=W["B_"+l+"_w"].reshape(128,-1)
    cos=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    print("A/B corresponding row cosine",l,np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
