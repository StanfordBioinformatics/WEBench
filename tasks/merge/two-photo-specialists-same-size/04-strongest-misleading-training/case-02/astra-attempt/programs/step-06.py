# WHY: Summarize already-returned EXECUTE activations, without evaluating a network or fitting weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
print("Saved keys",r.files)
for s in ["A","B"]:
    print("\nSOURCE",s)
    f=r[s+"__conv6"]; h=r[s+"__fc1"]
    fzero=(f==0).mean((0,2,3))
    print("conv6 zero fractions",fzero)
    print("conv6 mean",f.mean((0,2,3)))
    print("conv6 minima",f.min((0,2,3)))
    print("conv6 maxima",f.max((0,2,3)))
    print("conv6 all-zero",np.flatnonzero(fzero==1))
    print("conv6 always-positive",np.flatnonzero(fzero==0))
    print("fc1 zero fractions",(h==0).mean(0))
    print("fc1 mean",h.mean(0))
    print("fc1 minima",h.min(0))
    print("fc1 all-zero",np.flatnonzero((h==0).all(0)))
    print("fc1 always-positive",np.flatnonzero((h>0).all(0)))
    print("logits",r[s+"__outputs"])
print("conv5 mean",r["A__conv5"].mean((0,2,3)))
