# WHY: Record the final diagnosis and summarize the completed whole-body EXECUTE passes.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(-1,16)
                  for p in range(25,33)])
np.save("/work/body_logits.npy",L)
print("Whole-body wins:",np.bincount(L.argmax(1),minlength=16))
print("Whole-body mean probabilities:",np.round(softmax(L,axis=1).mean(0),4))
mask=np.zeros(16,dtype=np.float64)
mask[[0,3,7]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("Submitted mask:",mask)
print("Selected: Basset Hound; Bombay; German Shorthaired Pointer.")
