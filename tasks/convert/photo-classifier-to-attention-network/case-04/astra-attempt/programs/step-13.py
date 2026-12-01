# WHY: Summarize the permitted EXECUTE results and verify the frozen file was
# not changed. This analysis does not choose or modify any weights.
import numpy as np, hashlib
r=np.load("/work/pass_1.npz")
print("saved result keys:",r.files)
s=r["source__outputs"]
a=r["answer__outputs"]
print("source finite:",bool(np.isfinite(s).all()))
print("candidate finite:",bool(np.isfinite(a).all()))
print("synthetic argmax agreement:",int(np.sum(s.argmax(-1)==a.argmax(-1))),"/",len(s))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
frozen=open("/work/frozen_sha256.txt").read().strip()
assert digest==frozen
print("frozen submission unchanged:",digest)
