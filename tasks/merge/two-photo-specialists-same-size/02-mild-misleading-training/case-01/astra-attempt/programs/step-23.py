# WHY: Compare the already-built candidate with saved source results, without changing or fitting any weights.
import numpy as np
src=np.load("/work/pass_3.npz")
dst=np.load("/work/pass_4.npz")
sel=np.load("/work/selection_contrast.npz")
for k,pre in enumerate(["A","B"]):
    ci=sel[pre+"_conv6_contrast"]
    fi=sel[pre+"_fc1"]
    gp=dst["answer__pooled"][:,64*k:64*(k+1)]
    gs=src[pre+"__pooled"][:,ci]
    hp=dst["answer__fc1"][:,64*k:64*(k+1)]
    hs=src[pre+"__fc1"][:,fi]
    y=dst["answer__outputs"][:,8*k:8*(k+1)]
    z=src[pre+"__outputs"]
    yc=y-y.mean(1,keepdims=True); zc=z-z.mean(1,keepdims=True)
    print(pre,"retained pooled maximum difference",np.max(np.abs(gp-gs)))
    print(pre,"retained fc1 RMS difference",np.sqrt(np.mean((hp-hs)**2)))
    print(pre,"centered logit RMS difference",np.sqrt(np.mean((yc-zc)**2)),
          "source RMS",np.sqrt(np.mean(zc**2)))
    print(pre,"prediction agreement",np.sum(y.argmax(1)==z.argmax(1)),"of",len(y))
    print(pre,"centered logit maximum difference per image",np.round(np.max(np.abs(yc-zc),axis=1),4))
