# WHY: Summarize saved EXECUTE logits directly, without fitting a model or running the network.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3, suppress=True, linewidth=140)
for p in (1,2):
    z = np.load(f"/work/pass_{p}.npz")
    print("Pass",p,"keys:",z.files)
P = []
for p in range(2,12):
    z = np.load(f"/work/pass_{p}.npz")["source__outputs"]
    P.append(softmax(z,axis=-1).reshape(2,8,8))
P=np.stack(P)
for name,arr in [("Full image plus flip",P[:1]),("56-pixel crop grid",P[1:])]:
    mean=arr.mean(axis=(0,1))
    print(name,"\n",mean)
    print("Top units:",mean.argmax(axis=1))
print("Yorkshire per-view mean probabilities, units 1 and 7:")
print(P[:,:,7,:].mean(axis=1)[:,[1,7]])
np.save("/work/probs_through_11.npy",P)
