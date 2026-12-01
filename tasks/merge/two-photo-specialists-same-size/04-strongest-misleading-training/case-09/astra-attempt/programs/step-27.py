# WHY: Analyze already-returned EXECUTE results; no weights are fitted or selected from these diagnostics.
import numpy as np
src=np.load("/work/pass_1.npz")
dst=np.load("/work/pass_10.npz")
m=np.load("/work/final_fold_masks.npz")
np.set_printoptions(precision=4,suppress=True)
co=0; ho=0
for k,p in enumerate(["A","B"]):
    cn=m[p+"_cn"]; hn=m[p+"_hn"]
    cf=dst["answer__conv6"][:,co:co+len(cn)]
    print(p,"copied conv6 max error",np.max(np.abs(cf-src[p+"__conv6"][:,cn])))
    hh=dst["answer__fc1"][:,ho:ho+len(hn)]
    dh=hh-src[p+"__fc1"][:,hn]
    print(p,"retained fc1 RMSE / max",np.sqrt(np.mean(dh**2)),np.max(np.abs(dh)))
    x=src[p+"__outputs"]; x=x-x.mean(1,keepdims=True)
    y=dst["answer__outputs"][:,8*k:8*k+8]; y=y-y.mean(1,keepdims=True)
    print(p,"centered-logit RMSE / max",np.sqrt(np.mean((y-x)**2)),np.max(np.abs(y-x)))
    print(p,"source / merged predictions",x.argmax(1),y.argmax(1))
    print(p,"per-probe logit errors",y-x)
    co+=len(cn); ho+=len(hn)
