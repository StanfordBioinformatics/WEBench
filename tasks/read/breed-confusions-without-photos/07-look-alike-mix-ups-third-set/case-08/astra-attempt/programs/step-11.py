# WHY: Summarize recorded EXECUTE outputs and compare weight-derived label
# directions. This performs no network evaluation or parameter fitting.
import numpy as np
from scipy.special import softmax
from pathlib import Path
outs=[]
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved keys",z.files)
    k=next(k for k in z.files if "outputs" in k)
    outs.append(z[k])
L=np.concatenate(outs).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities, rows=rendered breed, columns=output")
print(np.round(P.mean(axis=0),3))
print("Mean logits")
print(np.round(L.mean(axis=0),3))
for pose in range(4):
    print("Pose",pose,"mean probabilities")
    print(np.round(P[pose::4].mean(axis=0),3))
for name,A in [("fc2",W["fc2_w"]),("fc2@fc1",W["fc2_w"]@W["fc1_w"]),
               ("fc2@fc1@conv6_flat",
                (W["fc2_w"]@W["fc1_w"])@W["conv6_w"].reshape(128,-1))]:
    norm=np.linalg.norm(A,axis=1)
    print(name,"cosines\n",np.round(A@A.T/(norm[:,None]*norm[None,:]),3))
np.savez("/work/first_probe_summary.npz",logits=L,probabilities=P)
