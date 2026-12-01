# WHY: Summarize diagnostic EXECUTE activations and inspect weight-only row statistics; no weights are fitted or selected.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
r=np.load("/work/pass_1.npz")
print("Keys",r.files)
for p in ["base","A","B"]:
    print("\n",p)
    for layer in ["conv5","conv6","pooled","fc1"]:
        x=r[p+"__"+layer]
        print(layer,"means",x.reshape(4,-1).mean(1),"max",x.reshape(4,-1).max(1),
              "nonzero counts",np.count_nonzero(x.reshape(4,-1),axis=1))
        if layer in ["pooled","fc1"]:
            print("ever-active units",np.count_nonzero(np.max(x,axis=0)>0),
                  "always-active units",np.count_nonzero(np.min(x,axis=0)>0))
            print("max-over-probes quantiles",np.quantile(np.max(x,axis=0),[0,.1,.25,.5,.75,.9,1]))
    if p!="base":
        for layer in ["conv6","fc1"]:
            m=W[p+"_"+layer+"_w"].reshape(128,-1)
            print(layer,"row mean quantiles",np.quantile(m.mean(1),[0,.1,.25,.5,.75,.9,1]))
            print(layer,"row positive norm quantiles",np.quantile(np.linalg.norm(np.maximum(m,0),axis=1),[0,.1,.25,.5,.75,.9,1]))
print("\nconv5 means by channel",r["base__conv5"].mean(axis=(0,2,3)))
