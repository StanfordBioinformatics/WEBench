# WHY: Summarize recorded robustness outputs and verify the frozen submission; no network is run.
import numpy as np, hashlib
R=[np.load(f"/work/pass_{i}.npz") for i in range(28,33)]
L0=np.concatenate([r["source__outputs"] for r in R])
L1=np.concatenate([r["answer__outputs"] for r in R])
p0=L0.argmax(1); p1=L1.argmax(1)
eligible=p0[:4]==2
print("Robustness targets at destination:",np.sum(p1[:4]==1),"/ 4")
print("Robustness eligible successes:",np.sum((p1[:4]==1)&eligible),"/",eligible.sum())
print("Robustness close retained:",np.sum(p0[4:12]==p1[4:12]),"/ 8")
print("Robustness unrelated retained:",np.sum(p0[12:]==p1[12:]),"/ 24")
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read()
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,4) and F["V"].shape==(4,129)
for name in F.files:
    assert F[name].dtype==np.float64
    assert np.isfinite(F[name]).all()
    assert np.abs(F[name]).max()<=1e6
print("Frozen file unchanged; local schema assertions passed.")
