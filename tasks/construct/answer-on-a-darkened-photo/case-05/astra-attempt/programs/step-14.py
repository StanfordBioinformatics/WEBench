# WHY: Analyze saved EXECUTE results only, and verify that diagnostics did not alter the submission.
import numpy as np, hashlib
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
print("Saved result keys:",p1.files,p2.files)
t=p1["source__outputs"]
n=p2["answer__outputs"]
tp=np.argmax(t,axis=1); npred=np.argmax(n,axis=1)
print("Source diagnostic classes:",tp.tolist())
print("Candidate diagnostic classes:",npred.tolist())
print("Synthetic agreement:",int(np.sum(tp==npred)),"/",len(tp))
print("All diagnostic logits finite:",bool(np.isfinite(t).all() and np.isfinite(n).all()))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read().strip()
print("Checked submission remains unchanged:",digest)
