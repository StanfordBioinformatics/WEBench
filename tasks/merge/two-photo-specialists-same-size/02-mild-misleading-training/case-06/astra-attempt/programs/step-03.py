# WHY: Analyze signs, bias patterns, and weight-update ranks to identify algebraic merge opportunities.
import numpy as np
D=np.load("/work/source_weights.npz")
for p in ["base","A","B"]:
    print("\nSOURCE",p)
    for layer in ["conv5","conv6","fc1"]:
        if p!="base" and layer=="conv5": continue
        w=D[p+"_"+layer+"_w"].reshape(D[p+"_"+layer+"_w"].shape[0],-1)
        b=D[p+"_"+layer+"_b"]
        print(layer,"bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]),
              "row positive fraction",np.quantile(np.mean(w>0,axis=1),[0,.1,.25,.5,.75,.9,1]),
              "row sums",np.quantile(w.sum(1),[0,.1,.25,.5,.75,.9,1]))
    if p!="base":
        for layer in ["conv6","fc1"]:
            dw=(D[p+"_"+layer+"_w"]-D["base_"+layer+"_w"]).reshape(128,-1)
            s=np.linalg.svd(dw,compute_uv=False)
            print(layer,"delta singular top20",np.round(s[:20],4), "tail",np.round(s[-5:],5))
            print(layer,"delta squared energy ranks",[(k,round(float(np.sum(s[:k]**2)/np.sum(s*s)),5)) for k in [1,2,4,8,16,32,64]])
print("\nconv6 per channel: index; biases base A B; positive-weight fractions base A B; row means base A B; fc1 input-column norms A B")
for i in range(128):
    vals=[i]+[D[p+"_conv6_b"][i] for p in ["base","A","B"]]
    vals += [np.mean(D[p+"_conv6_w"][i]>0) for p in ["base","A","B"]]
    vals += [np.mean(D[p+"_conv6_w"][i]) for p in ["base","A","B"]]
    vals += [np.linalg.norm(D[p+"_fc1_w"][:,i]) for p in ["A","B"]]
    print("%3d "%i+" ".join("% .4f"%v for v in vals[1:]))
