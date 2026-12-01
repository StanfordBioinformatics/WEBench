# WHY: Describe EXECUTE results only; do not modify or select any weights.
import numpy as np, hashlib, json
r=np.load("/work/pass_1.npz")
print("Returned arrays:",r.files)
s=r["source__outputs"].astype(float)
a=r["answer__outputs"].astype(float)
sc=s-s.mean(axis=1,keepdims=True)
ac=a-a.mean(axis=1,keepdims=True)
print("Synthetic top-1 agreement:",np.sum(s.argmax(1)==a.argmax(1)),"of",len(s))
print("Centered-logit relative RMS:",np.linalg.norm(ac-sc)/np.linalg.norm(sc))
print("Centered-logit cosine:",np.sum(sc*ac)/(np.linalg.norm(sc)*np.linalg.norm(ac)))
hs=r["source__fc1"].astype(float);ha=r["answer__fc1"].astype(float)
print("FC1 relative RMS:",np.linalg.norm(ha-hs)/np.linalg.norm(hs))
print("All returned values finite:",all(np.isfinite(r[k]).all() for k in r.files))
frozen=json.load(open("/work/frozen_answer.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Answer unchanged:",digest==frozen["sha256"])
assert digest==frozen["sha256"]
print("No natural-photo accuracy test was available or performed.")
