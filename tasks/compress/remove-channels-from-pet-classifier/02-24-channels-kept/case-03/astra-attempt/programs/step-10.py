# WHY: Report the frozen candidate's smoke-test diagnostics without changing or selecting weights.
import numpy as np, hashlib
P=np.load("/work/pass_1.npz")
print("Saved keys:",P.files)
S=P["source__outputs"]; C=P["answer__outputs"]
print("All returned values finite:",all(np.isfinite(P[k]).all() for k in P.files))
print("Synthetic top-1 agreement:",int(np.sum(S.argmax(1)==C.argmax(1))),"of",len(S))
Sc=S-S.mean(1,keepdims=True); Cc=C-C.mean(1,keepdims=True)
print("Centred-logit relative RMS:",float(np.linalg.norm(Cc-Sc)/np.linalg.norm(Sc)))
print("fc1 relative RMS:",float(np.linalg.norm(P["answer__fc1"]-P["source__fc1"])/np.linalg.norm(P["source__fc1"])))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer_sha256.txt").read()
print("Frozen file unchanged:",digest)
