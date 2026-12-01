# WHY: Summarize the two EXECUTE results for the already-fixed candidate.
# This analysis does not choose or change any weights.
import numpy as np
import hashlib
P = np.load("/work/pass_1.npz")
Q = np.load("/work/pass_2.npz")
print("Saved output keys:",P.files,Q.files)
a = P["source__outputs"]
b = Q["answer__outputs"]
pa,pb = a.argmax(axis=1),b.argmax(axis=1)
print("Source predictions:",pa.tolist())
print("Adapted predictions:",pb.tolist())
print("Diagnostic agreement:",int(np.sum(pa==pb)),"/",len(pa))
print("Finite diagnostic logits:",bool(np.isfinite(a).all() and np.isfinite(b).all()))
print("Answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
