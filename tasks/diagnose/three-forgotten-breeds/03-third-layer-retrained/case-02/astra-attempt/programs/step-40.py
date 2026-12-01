# WHY: Summarize EXECUTE results and unchanged readout-weight scales; no behavioral fitting.
import numpy as np
from scipy.special import softmax
w=np.load("/work/weights_copy.npz")
F=w["fc2_w"]; Fc=F-F.mean(0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("centered fc2 row norms",np.linalg.norm(Fc,axis=1))
print("fc2 row means",F.mean(1))
print("fc2 biases",w["fc2_b"])
print("fc2@fc1 row norms",np.linalg.norm(Fc@w["fc1_w"],axis=1))
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(-1,16) for p in range(17,25)])
np.save("/work/morphology_logits.npy",L)
P=softmax(L,axis=1)
print("\nMorphology bank total wins",np.bincount(L.argmax(1),minlength=16))
print("mean probabilities",P.mean(0))
print("max probabilities",P.max(0))
print("mean centered logits",(L-L.mean(1,keepdims=True)).mean(0))
print("Per fixed style: [most frequent selected units; median/max probability at that index]")
for j in range(16):
    a=L[j::16]; pp=P[j::16]
    cnt=np.bincount(a.argmax(1),minlength=16)
    print(j,[(int(k),int(cnt[k])) for k in np.argsort(-cnt)[:3] if cnt[k]],
          "indexed p",np.median(pp[:,j]),np.max(pp[:,j]))
