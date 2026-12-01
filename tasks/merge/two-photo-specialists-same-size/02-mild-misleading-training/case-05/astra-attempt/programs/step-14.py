# WHY: Compare an already-built candidate with source EXECUTE results; no parameter selection or fitting.
import numpy as np
s=np.load("/work/pass_1.npz"); c=np.load("/work/pass_2.npz")
m=np.load("/work/parallel_delta64_masks.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j,name in enumerate(["A","B"]):
    a=s[name+"__outputs"]; b=c["parallel_delta64__outputs"][:,8*j:8*j+8]
    err=(b-b.mean(1,keepdims=True))-(a-a.mean(1,keepdims=True))
    print(name,"source logits",a,"\nmerged logits",b)
    print("centered logit error RMS",np.sqrt(np.mean(err**2)),"argmax",a.argmax(1),b.argmax(1))
    for layer,key in [("pooled","conv6"),("fc1","fc1")]:
        src=s[name+"__"+layer][:,m[name+"_"+key]]
        dst=c["parallel_delta64__"+layer][:,64*j:64*j+64]
        print(layer,"retained activation max difference",np.max(abs(src-dst)))
    excluded=np.setdiff1d(np.arange(128),m[name+"_fc1"])
    print("removed fc1 probe means",s[name+"__fc1"][:,excluded].mean(1))
