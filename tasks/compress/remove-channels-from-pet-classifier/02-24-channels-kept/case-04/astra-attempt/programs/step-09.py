# WHY: Analyze EXECUTE results for diagnostics only, with no fitting or modification of the frozen submission.
import numpy as np, hashlib
P=np.load("/work/pass_1.npz")
print("saved result keys",P.files)
s=P["source__outputs"]
c=P["answer__outputs"]
print("All returned arrays finite",all(np.isfinite(P[k]).all() for k in P.files))
print("Diagnostic prediction agreement",int(np.sum(np.argmax(s,axis=1)==np.argmax(c,axis=1))),"/",len(s))
print("Source predictions",np.argmax(s,axis=1))
print("Candidate predictions",np.argmax(c,axis=1))
sc=s-s.mean(axis=1,keepdims=True)
cc=c-c.mean(axis=1,keepdims=True)
print("Centered-logit relative Frobenius difference",np.linalg.norm(cc-sc)/np.linalg.norm(sc))
print("FC1 relative Frobenius difference",np.linalg.norm(P["answer__fc1"]-P["source__fc1"])/np.linalg.norm(P["source__fc1"]))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Submission unchanged",digest==open("/work/frozen_answer.sha256").read().strip())
