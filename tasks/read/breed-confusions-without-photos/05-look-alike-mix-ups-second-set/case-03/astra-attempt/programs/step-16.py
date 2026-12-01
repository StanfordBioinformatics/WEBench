# WHY: Summarize already-returned EXECUTE logits; no fitting, candidate scoring, or new network evaluation.
import numpy as np
from scipy.special import softmax
zs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files) if p==1 else None
    z=np.asarray(f["source__outputs"]).reshape(16,8)
    zs.append(z)
z=np.concatenate(zs)
labels=np.load("/work/illustration_labels.npy")[:len(z)]
prob=softmax(z,axis=1)
print("Mean softmax on illustrations (not natural photographs):")
for j in range(8):
    a=prob[labels==j]; l=z[labels==j]
    print(j,"mean",np.round(a.mean(0),3),"argmax counts",np.bincount(a.argmax(1),minlength=8),
          "mean logits",np.round(l.mean(0),2))
np.savez("/work/diagnostic_summary_first8.npz",logits=z,labels=labels,probabilities=prob)
