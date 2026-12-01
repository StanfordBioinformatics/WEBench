# WHY: Summarize EXECUTE measurements and relate them to supplied weight changes; no fitting or network execution.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
r=np.load("/work/pass_1.npz")
print("keys",r.files)
for pre in ("base","A","B"):
    print("\n",pre,"logits",r[pre+"__outputs"])
    for layer in ("conv5","conv6","pooled","fc1"):
        z=r[pre+"__"+layer]
        axes=(0,2,3) if z.ndim==4 else (0,)
        mx=z.max(axis=axes)
        av=z.mean(axis=axes)
        print(layer,"max quantiles",np.quantile(mx,[0,.1,.25,.5,.75,.9,1]),
              "zero channels",int((mx==0).sum()),"mean",float(z.mean()))
        if layer in ("conv6","fc1"):
            print("positive indices",np.flatnonzero(mx>0))
            print("means",av)
    if pre!="base":
        for layer in ("conv6","fc1"):
            d=(W[pre+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
            u,s,v=np.linalg.svd(d,full_matrices=False)
            z=r[pre+"__"+layer]
            mx=z.max(axis=(0,2,3) if z.ndim==4 else (0,))
            for name,ix in (("zero",mx==0),("nonzero",mx>0)):
                if ix.any():
                    print(layer,name,"n",ix.sum(),
                          "delta norm",np.quantile(np.linalg.norm(d[ix],axis=1),[0,.25,.5,.75,1]),
                          "leading delta score",np.quantile((u[:,0]*s[0])[ix],[0,.25,.5,.75,1]))
