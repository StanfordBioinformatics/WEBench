# WHY: Analyze already-returned EXECUTE results without fitting or changing weights.
import numpy as np
S=np.load("/work/pass_1.npz")
T=np.load("/work/pass_2.npz")
P=np.load("/work/final_packing_masks.npz")
cursor=0
for z,p in enumerate(["A","B"]):
    k6=P[p+"_keep6"]; k1=P[p+"_keep1"]
    y=T["answer__outputs"][:,8*z:8*(z+1)]
    source=S[p+"__outputs"]
    yc=y-y.mean(1,keepdims=True)
    sc=source-source.mean(1,keepdims=True)
    f6=T["answer__conv6"][:,64*z:64*(z+1)]
    h=T["answer__fc1"][:,cursor:cursor+len(k1)]
    print(p,"retained conv6 maximum difference",np.max(np.abs(f6-S[p+"__conv6"][:,k6])))
    print(p,"retained fc1 maximum difference",np.max(np.abs(h-S[p+"__fc1"][:,k1])))
    print(p,"centered-logit RMSE",np.sqrt(np.mean((yc-sc)**2)),
          "maximum difference",np.max(np.abs(yc-sc)))
    print(p,"specialist predictions",source.argmax(1),"candidate predictions",y.argmax(1),
          "agreement",np.sum(source.argmax(1)==y.argmax(1)),"/ 4")
    cursor+=len(k1)
print("No weights changed during this diagnostic analysis.")
