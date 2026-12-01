# WHY: Summarize already returned EXECUTE logits and probabilities without running a network or fitting parameters.
import numpy as np
from scipy.special import softmax
for p in [1,3]:
    z=np.load(f"/work/pass_{p}.npz")
    print("Pass",p,"keys:",z.files,"shapes:",{k:z[k].shape for k in z.files})
outs=[]
for p in range(3,11):
    z=np.load(f"/work/pass_{p}.npz")
    a=z[z.files[0]]
    outs.append(a.reshape(-1,8))
a=np.concatenate(outs).reshape(-1,8,8)
print("Illustrations per breed:",len(a))
print("Mean logits:\n",np.round(a.mean(0),3))
print("Mean softmax:\n",np.round(softmax(a,axis=-1).mean(0),3))
print("Argmax counts:")
for j in range(8):
    print(j,np.bincount(a[:,j].argmax(-1),minlength=8))
print("Cat logit differences (unit 3-5, unit 0-5, unit 0-3):")
for j in [0,3,5,6]:
    print(j,np.round(np.mean(a[:,j][:,[3,0,0]]-a[:,j][:,[5,5,3]],axis=0),3))
