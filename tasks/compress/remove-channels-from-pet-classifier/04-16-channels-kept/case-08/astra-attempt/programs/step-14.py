# WHY: Analyse the post-freeze EXECUTE results only; verify that no submitted weights changed.
import numpy as np,json,hashlib
r=np.load("/work/pass_1.npz")
print("Saved result keys:",r.files)
a=r["source__outputs"]
b=r["answer__outputs"]
print("All logits finite:",bool(np.isfinite(a).all() and np.isfinite(b).all()))
print("Artificial-input top-1 agreement:",int(np.sum(a.argmax(1)==b.argmax(1))),"/",len(a))
print("Artificial-input logit RMSE:",float(np.sqrt(np.mean((a-b)**2))))
manifest=json.load(open("/work/frozen_design.json"))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==manifest["sha256"]
print("Submission unchanged:",sha)
print("No natural-photo accuracy test was performed.")
