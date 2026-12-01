# WHY: Inspect weight-only statistics to identify compressible structure in the specialists.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, "range", (float(v.min()),float(v.max())),
          "norm",float(np.linalg.norm(v)), "zero%",float(100*np.mean(v==0)))
for s in ["base","A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6_w","fc1_w","fc2_w"]:
        v=np.asarray(W[s+"_"+layer])
        m=v.reshape(v.shape[0],-1)
        r=np.linalg.norm(m,axis=1)
        print(layer,"row norm quantiles",np.quantile(r,[0,.05,.1,.25,.5,.75,.9,.95,1]))
        if layer!="fc2_w":
            b=np.asarray(W[s+"_"+layer[:-1]+"b"])
            print("bias quantiles",np.quantile(b,[0,.1,.5,.9,1]))
for s in ["A","B"]:
    for layer in ["conv6_w","conv6_b","fc1_w","fc1_b"]:
        a=np.asarray(W[s+"_"+layer]); b=np.asarray(W["base_"+layer])
        print("change",s,layer,"norm",np.linalg.norm(a-b),"relative",np.linalg.norm(a-b)/np.linalg.norm(b))
