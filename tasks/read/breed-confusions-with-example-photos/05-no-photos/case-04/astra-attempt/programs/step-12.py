# WHY: Summarize saved EXECUTE outputs directly, without fitting or changing probes.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
parts=[]
for i in range(1,9):
    z=np.load(f"/work/pass_{i}.npz")
    if i==1: print("Saved result keys:",z.files)
    parts.append(np.asarray(z[z.files[0]]).reshape(-1,8))
L=np.concatenate(parts).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean probe softmax, breed x unit:\n",P.mean(0))
print("Mean probe logits:\n",L.mean(0))
for bg in range(4):
    print("Background category",bg, "mean probabilities:\n",P[np.arange(16)%4==bg].mean(0))
# Directly compare only the law-mapping candidates enumerated before execution.
M=np.load("/work/law_mappings.npy")
scores=np.array([np.log(np.maximum(P.mean(0)[np.arange(8),m],1e-12)).sum() for m in M])
for k in np.argsort(scores)[-8:][::-1]:
    print("Pre-enumerated mapping:",M[k],"log-evidence:",round(float(scores[k]),3))
np.save("/work/probe_logits_first128.npy",L)
