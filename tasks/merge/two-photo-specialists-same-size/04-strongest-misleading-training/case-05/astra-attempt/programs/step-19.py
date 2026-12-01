# WHY: Analyze already-recorded EXECUTE results; do not change or fit weights.
import numpy as np
source=np.load("/work/pass_1.npz")
trunc=np.load("/work/pass_2.npz")
paired=np.load("/work/pass_3.npz")
plan=np.load("/work/final_plan.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,result in [("affine-truncated",trunc),("selected paired",paired)]:
    print("\nCANDIDATE",name)
    out=result["answer__outputs"]
    for k,p in enumerate(["A","B"]):
        ref=source[p+"__outputs"]
        pred=out[:,k*8:(k+1)*8]
        rc=ref-ref.mean(1,keepdims=True)
        pc=pred-pred.mean(1,keepdims=True)
        print(p,"specialist argmax",ref.argmax(1),"candidate argmax",pred.argmax(1))
        print("centered logit RMS error",np.sqrt(np.mean((pc-rc)**2)),
              "specialist centered RMS",np.sqrt(np.mean(rc**2)))
        print("specialist logits centered",rc)
        print("candidate logits centered",pc)
start=0
for p in ["A","B"]:
    ids=plan[p+"_N6"];n=len(ids)
    got=paired["answer__conv6"][:,start:start+n]
    ref=source[p+"__conv6"][:,ids]
    print(p,"copied conv6 channels max difference",np.max(np.abs(got-ref)))
    start+=n
print("selected candidate activation maxima",
      {k:float(np.max(paired[k])) for k in ["answer__conv6","answer__pooled","answer__fc1"]})
