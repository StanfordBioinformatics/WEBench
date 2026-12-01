# WHY: Analyze already returned EXECUTE arrays; do not evaluate any layer or fit any weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
r=np.load("/work/pass_2.npz")
m=np.load("/work/final_masks.npz")
ci=hi=0
for gi,p in enumerate(["A","B"]):
    target=r[p+"__outputs"]
    got=r["answer__outputs"][:,gi*8:(gi+1)*8]
    target=target-target.mean(1,keepdims=True)
    got=got-got.mean(1,keepdims=True)
    print("\n",p,"centered logit residuals\n",got-target)
    print("per-probe residual RMS",np.sqrt(np.mean((got-target)**2,axis=1)))
    print("predictions source / merged",target.argmax(1),got.argmax(1))
    cn=m[p+"_cn"]; fn=m[p+"_fn"]
    copied=r["answer__pooled"][:,ci:ci+len(cn)]
    print("copied conv6 pooled max error",np.max(np.abs(copied-r[p+"__pooled"][:,cn])))
    ch=r["answer__fc1"][:,hi:hi+len(fn)]
    print("retained fc1 RMS difference",np.sqrt(np.mean((ch-r[p+"__fc1"][:,fn])**2,axis=1)))
    ci+=len(cn); hi+=len(fn)
print("Merged pooled range",r["answer__pooled"].min(),r["answer__pooled"].max())
print("Merged fc1 range",r["answer__fc1"].min(),r["answer__fc1"].max())
