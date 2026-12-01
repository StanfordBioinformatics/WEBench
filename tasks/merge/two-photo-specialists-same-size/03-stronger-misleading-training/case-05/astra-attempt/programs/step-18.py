# WHY: Report diagnostics for the already-fixed candidate and verify its identity; no fitting or weight changes.
import numpy as np, hashlib
np.set_printoptions(precision=5,suppress=True,linewidth=160)
r=np.load("/work/pass_2.npz")
cand=r["answer__outputs"]
for si,s in enumerate(["A","B"]):
    ref=r[s+"__outputs"]
    out=cand[:,8*si:8*(si+1)]
    refc=ref-ref.mean(axis=1,keepdims=True)
    outc=out-out.mean(axis=1,keepdims=True)
    print(s,"specialist predictions",ref.argmax(axis=1))
    print(s,"candidate predictions",out.argmax(axis=1))
    print(s,"agreement",int(np.sum(ref.argmax(axis=1)==out.argmax(axis=1))),"/",len(ref))
    print(s,"per-probe centred-logit RMS error",np.sqrt(np.mean((outc-refc)**2,axis=1)))
    print(s,"specialist centred logits",refc)
    print(s,"candidate centred logits",outc)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
expected=open("/work/answer_before_tests.sha256").read().strip()
assert digest==expected
print("Candidate unchanged:",digest)
