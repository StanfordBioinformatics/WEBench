# WHY: Compare the already-built candidate with recorded EXECUTE results for diagnostics only; no weights are changed or fitted.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
p3=np.load("/work/pass_3.npz")
m=np.load("/work/packed_weight_masks.npz")
out=p3["answer__outputs"]
for t,s in enumerate(["A","B"]):
    ref=np.concatenate([p1[s+"__outputs"],p2[s+"__outputs"]])
    got=out[:,8*t:8*t+8]
    rc=ref-ref.mean(1,keepdims=True)
    gc=got-got.mean(1,keepdims=True)
    print("\n",s)
    for label,idx in [("gray/noise",np.arange(4)),("procedural",np.arange(4,12))]:
        print(label,"argmax agreements",int(np.sum(got[idx].argmax(1)==ref[idx].argmax(1))),"/",len(idx),
              "centered-logit RMS",float(np.sqrt(np.mean((gc[idx]-rc[idx])**2))),
              "maximum centered difference",float(np.max(np.abs(gc[idx]-rc[idx]))))
        print("source argmax",ref[idx].argmax(1),"candidate argmax",got[idx].argmax(1))
    keep=m[s+"_conv6"]
    rg=np.concatenate([p1[s+"__pooled"],p2[s+"__pooled"]])[:,keep]
    cg=p3["answer__pooled"][:,64*t:64*(t+1)]
    print("copied conv6 pooled max difference",float(np.max(np.abs(rg-cg))))
    kh=m[s+"_fc1"]
    rh=np.concatenate([p1[s+"__fc1"],p2[s+"__fc1"]])[:,kh]
    ch=p3["answer__fc1"][:,64*t:64*(t+1)]
    print("procedural kept-fc1 activation RMS difference",float(np.sqrt(np.mean((rh[4:]-ch[4:])**2))))
print("Candidate procedural logits",out[4:])
