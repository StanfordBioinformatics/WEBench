# WHY: Analyze the completed EXECUTE pass without fitting, selecting, or modifying weights.
import numpy as np, json, hashlib
r=np.load("/work/pass_1.npz")
m=json.load(open("/work/packing_design.json"))
print("Returned arrays:",list(r.keys()))
for branch,pre in enumerate(["A","B"]):
    ref=r[pre+"__outputs"]
    cand=r["answer__outputs"][:,8*branch:8*(branch+1)]
    refc=ref-ref.mean(axis=1,keepdims=True)
    candc=cand-cand.mean(axis=1,keepdims=True)
    diff=candc-refc
    kept=np.array(m[pre]["conv6"])
    dropped=np.setdiff1d(np.arange(128),kept)
    hkept=np.array(m[pre]["fc1"])
    hdropped=np.setdiff1d(np.arange(128),hkept)
    g=r[pre+"__pooled"]
    h=r[pre+"__fc1"]
    print(pre,"source predictions",np.argmax(ref,axis=1),
          "merged predictions",np.argmax(cand,axis=1))
    print(pre,"centered-logit relative error",
          float(np.linalg.norm(diff)/max(np.linalg.norm(refc),1e-12)))
    print(pre,"discarded pooled squared-mass fraction",
          float(np.linalg.norm(g[:,dropped])**2/max(np.linalg.norm(g)**2,1e-12)))
    print(pre,"discarded fc1 squared-mass fraction",
          float(np.linalg.norm(h[:,hdropped])**2/max(np.linalg.norm(h)**2,1e-12)))
    print(pre,"retained pooled max difference",
          float(np.max(np.abs(r["answer__pooled"][:,64*branch:64*(branch+1)]-g[:,kept]))))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/fixed_answer.sha256").read()
print("Answer unchanged:",digest)
