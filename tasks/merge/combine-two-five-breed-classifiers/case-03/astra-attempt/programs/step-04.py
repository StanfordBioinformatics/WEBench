# WHY: Identify the dense-layer norm gap and measure convolutional redundancy using only adjacent weight tensors.
import numpy as np
S=np.load("/work/sources.npz")
for side in "AB":
    fw=S[f"{side}_f1_W"]
    active=np.flatnonzero(np.linalg.norm(fw,axis=1)>.9)
    print(side,"retained f1",active.tolist(), "count",len(active))
    f=fw[active].reshape(len(active),64,16)
    imp=np.linalg.norm(f,axis=(0,2))
    w=S[f"{side}_c3_W"]
    b=S[f"{side}_c3_b"]
    print("c3 id, incoming norm, incoming sum, bias, retained outgoing norm")
    print(np.round(np.column_stack([np.arange(64),np.linalg.norm(w,axis=(1,2,3)),
                                   w.sum((1,2,3)),b,imp]),3))
    for layer in ("c1","c2","c3"):
        w=S[f"{side}_{layer}_W"]
        for mode in ("full","spatialmean"):
            x=w.reshape(len(w),-1) if mode=="full" else w.mean((2,3))
            n=np.linalg.norm(x,axis=1)
            sim=x@x.T/np.outer(n,n)
            np.fill_diagonal(sim,-2)
            print(side,layer,mode,"nearest cosine quantiles",
                  np.round(np.quantile(sim.max(1),[0,.25,.5,.75,1]),3))
