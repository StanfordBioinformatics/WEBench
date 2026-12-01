# WHY: Audit the already-written candidate using saved EXECUTE results only; do not fit or modify any weights.
import numpy as np, ast
r=np.load("/work/pass_1.npz")
m=np.load("/work/pass_3.npz")
design=np.load("/work/packing_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k,p in enumerate(["A","B"]):
    ref=r[p+"__outputs"]
    got=m["answer__outputs"][:,8*k:8*(k+1)]
    diff=(got-got.mean(1,keepdims=True))-(ref-ref.mean(1,keepdims=True))
    print(p,"diagnostic argmax agreement",np.sum(got.argmax(1)==ref.argmax(1)),"/ 8")
    print(p,"centered logit RMS",np.sqrt(np.mean(diff**2)),"max",np.max(np.abs(diff)))
    print(p,"per-image centered errors",diff)
    core=design[p+"_core"]
    conv_diff=m["answer__conv6"][:,64*k:64*k+62]-r[p+"__conv6"][:,core]
    print(p,"preserved conv6 max absolute discrepancy",np.max(np.abs(conv_diff)))
    for i,key in [(62,"carrier"),(63,"suppress")]:
        group=design[p+"_"+key]
        original_mean=r[p+"__pooled"][:,group].mean(1)
        candidate=m["answer__pooled"][:,64*k+i]
        print(p,key,"original group means",original_mean,"candidate representative",candidate)
    print("source labels",ref.argmax(1),"candidate labels",got.argmax(1))
