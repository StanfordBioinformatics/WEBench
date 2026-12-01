# WHY: Summarize EXECUTE measurements; no network evaluations or weight fitting.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
r=np.load("/work/pass_1.npz")
print("saved keys",r.files)
for p in ["base","A","B"]:
    print("\n",p)
    for layer in ["pooled","fc1"]:
        x=r[p+"__"+layer]
        print(layer,"per-image active counts", (x>0).sum(1))
        print(layer,"means",x.mean(0))
        print(layer,"maxima",x.max(0))
    x=r[p+"__conv6"]
    print("conv6 nonzero fraction", (x>0).mean((0,2,3)))
    print("logits",r[p+"__outputs"])
print("base conv5 channel means",r["base__conv5"].mean((0,2,3)))
