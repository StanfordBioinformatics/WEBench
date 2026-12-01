# WHY: Verify packing equivalence using saved EXECUTE results; diagnose, but do not fit to, full-specialist differences.
import numpy as np
d=np.load("/work/pass_3.npz")
original=np.load("/work/pass_1.npz")
sel=np.load("/work/selection.npz")
for j,p in enumerate(["A","B"]):
    os=slice(j*8,(j+1)*8); cs=slice(j*64,(j+1)*64)
    ref="reference_pruned_"+p
    output_err=d["answer__outputs"][:,os]-d[ref+"__outputs"][:,os]
    pooled_err=d["answer__pooled"][:,cs]-d[ref+"__pooled"][:,sel[p+"_conv6"]]
    hidden_err=d["answer__fc1"][:,cs]-d[ref+"__fc1"][:,sel[p+"_fc1"]]
    print(p,"packing max absolute errors: logits",np.max(np.abs(output_err)),
          "pooled",np.max(np.abs(pooled_err)),"fc1",np.max(np.abs(hidden_err)))
    full_delta=d["answer__outputs"][:,os]-original[p+"__outputs"]
    centered_delta=full_delta-full_delta.mean(axis=1,keepdims=True)
    print(p,"full-specialist centered-logit RMS by diagnostic image",
          np.sqrt(np.mean(centered_delta**2,axis=1)))
    print(p,"full-specialist and merged argmax",
          original[p+"__outputs"].argmax(1),d["answer__outputs"][:,os].argmax(1))
print("No natural photographs or accuracy labels were available.")
