# WHY: Summarize saved EXECUTE outputs and compare already-built candidates; do not run a network or alter weights.
import numpy as np, json
def collect(passes,key):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[key+"__outputs"] for p in passes])
src=collect(range(5,9),"source")
pred=src.argmax(1)
outs={
"shaft_balanced":collect(range(5,9),"shaft_balanced"),
"closed_add":collect(range(9,13),"closed_add"),
"contrast_add":collect(range(9,13),"contrast_add"),
"contrast_replace":collect(range(13,17),"contrast_replace"),
"shaft_ridge":collect(range(13,17),"shaft_ridge"),
"hybrid":collect([17,18],"hybrid")}
print("Source prediction counts",np.bincount(pred,minlength=10))
for name,out in outs.items():
    p=out.argmax(1)
    changes=np.flatnonzero(p!=pred)
    nonmerged=pred!=5
    nonfoot=~np.isin(pred,[5,7])
    print(name, "changed indices",changes.tolist(),
          "source-5 -> 7",int(np.sum((pred==5)&(p==7))),"/",int(np.sum(pred==5)),
          "agreement source-not-5",float(np.mean(p[nonmerged]==pred[nonmerged])),
          "max logit change source-not-5-or-7",float(np.max(np.abs(out[nonfoot]-src[nonfoot]))))
np.savez("/work/practice_first32.npz",source=src,**outs)
