# WHY: Measure discrepancies in already-returned EXECUTE outputs; no network is run and no weights are changed.
import numpy as np, hashlib
P = np.load("/work/pass_2.npz")
s, t = P["source__outputs"], P["answer__outputs"]
print("agreement:", np.mean(s.argmax(1)==t.argmax(1)))
print("relative logit RMSE:", np.linalg.norm(t-s)/np.linalg.norm(s))
print("maximum absolute logit error:", np.abs(t-s).max())
print("minimum source class margin:", np.min(np.abs(s[:,0]-s[:,1])))
print("answer sha256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
