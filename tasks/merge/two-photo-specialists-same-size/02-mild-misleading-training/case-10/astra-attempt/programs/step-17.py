# WHY: Compare existing EXECUTE results only; no network computations or weight changes.
import numpy as np
src=np.load("/work/pass_1.npz")
dst=np.load("/work/pass_2.npz")
meta=np.load("/work/structural_merge_metadata.npz")
out=dst["answer__outputs"]
for gi,p in enumerate(["A","B"]):
    ref=src[p+"__outputs"]; got=out[:,gi*8:(gi+1)*8]
    refc=ref-ref.mean(1,keepdims=True); gotc=got-got.mean(1,keepdims=True)
    diff=gotc-refc
    K=meta[p+"_keep6"]; N=meta[p+"_nonlinear"]
    L=meta[p+"_linear"]; D=meta[p+"_dropped"]
    ng=dst["answer__pooled"][:,gi*64:(gi+1)*64]
    nh=dst["answer__fc1"][:,gi*64:gi*64+57]
    print("\n",p)
    print("predictions source/candidate",ref.argmax(1).tolist(),got.argmax(1).tolist())
    print("agreement",np.mean(ref.argmax(1)==got.argmax(1)))
    print("centered-logit error RMS",np.sqrt(np.mean(diff**2)),
          "max abs",np.max(np.abs(diff)))
    print("per-image centered error max",np.max(np.abs(diff),axis=1))
    print("retained pooled max discrepancy",np.max(np.abs(ng-src[p+"__pooled"][:,K])))
    print("retained fc1 discrepancy RMS",np.sqrt(np.mean((nh-src[p+"__fc1"][:,N])**2)))
    print("folded-source fc1 minimum",src[p+"__fc1"][:,L].min(),
          "zero count",np.sum(src[p+"__fc1"][:,L]==0))
    print("omitted-source fc1 maximum",src[p+"__fc1"][:,D].max(),
          "mean",src[p+"__fc1"][:,D].mean())
    print("maximum retained pooled",ng.max(),
          "minimum encoded contrast activation",dst["answer__fc1"][:,gi*64+57:(gi+1)*64].min())
    print("centered source logits",np.round(refc,3))
    print("centered candidate logits",np.round(gotc,3))
