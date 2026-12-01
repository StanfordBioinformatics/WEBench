# WHY: Summarize recorded EXECUTE outputs directly; no fitting, network evaluation, or parameter search.
import numpy as np
from scipy.special import softmax
names=["Birman","Chihuahua","Japanese Chin","Persian","Pomeranian","Ragdoll","Siamese","Yorkshire Terrier"]
L=np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,9)])
L=L.reshape(8,8,2,8).transpose(1,0,2,3).reshape(8,16,8)
print("Mean probabilities, eight batches:")
print(np.round(softmax(L,axis=-1).mean(1),3))
print("Mean logits:")
print(np.round(L.mean(1),2))
for j,name in enumerate(names):
    q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    print(name,"top counts",np.bincount(L[j].argmax(-1),minlength=8),
          "within-quad mean probabilities",q,np.round(softmax(L[j][:,q],axis=-1).mean(0),3))
    for full in [0,1]:
        ix=np.arange(16)%4==3
        if full==0: ix=~ix
        print("  ", "seated" if full else "close-up",
              np.round(softmax(L[j,ix],axis=-1).mean(0),3))
np.save("/work/portrait_logits_first8.npy",L)
