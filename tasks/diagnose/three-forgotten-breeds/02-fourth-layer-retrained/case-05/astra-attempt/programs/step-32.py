# WHY: Summarize the completed fixed-probe measurements and write the inferred three-breed mask.
import numpy as np
from scipy.special import softmax
z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(2,18)])
counts=np.bincount(z.argmax(axis=1),minlength=16)
probs=softmax(z,axis=1)
print("Combined face/shaded probes:",len(z))
print("Top-1 counts:",counts.tolist())
print("Mean probabilities:",np.round(probs.mean(axis=0),4).tolist())
mask=np.zeros(16,dtype=np.float64)
mask[[7,12,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("Saved mask:",mask.tolist())
