# WHY: Compare existing candidates using saved EXECUTE outputs, without evaluating or modifying a network.
import numpy as np
def rec(no):
    f=np.load(f"/work/pass_{no}.npz")
    return {k.split("__")[-1]:f[k] for k in f.files}
x=np.load("/work/probe_gentle.npy")
t=rec(8); mu,l=t["outputs"][:,:8],t["outputs"][:,8:]
rt=np.sum((t["decoded"]-x)**2,axis=1)
for no,name in [(9,"biased_angle"),(10,"spatial"),(11,"decoder"),
                (12,"biased_independent"),(13,"angle"),(14,"coherent")]:
    c=rec(no); mp,lp=c["outputs"][:,:8],c["outputs"][:,8:]
    K=np.sum(np.exp(l-lp)+(mp-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
    rp=np.sum((c["decoded"]-x)**2,axis=1)
    print(name,"K mean/max",K.mean(),K.max(),
          "relative mean-decoded loss",(rp-rt).mean()/rt.mean(),
          "mu RMS",np.sqrt(np.mean((mp-mu)**2)))
    print("K:",K)
