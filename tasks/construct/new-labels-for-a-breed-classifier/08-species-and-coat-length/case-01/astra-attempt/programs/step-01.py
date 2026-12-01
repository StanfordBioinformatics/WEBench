# WHY: Inspect supplied weight tensors and breed-head geometry without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
         "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
         "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
for n in names:
    a = np.asarray(W[n])
    print(n, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
np.savez("/work/source_weights.npz", **{n: np.asarray(W[n]) for n in names})
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
Ac=A-A.mean(0)
groups=[[3,4],[0,1,2,5],[10,11,12,13,14,16,18,19],[6,7,8,9,15,17]]
print("fc2 biases", np.round(b,4))
print("fc2 row norms",np.round(np.linalg.norm(A,axis=1),4))
print("centered row norms",np.round(np.linalg.norm(Ac,axis=1),4))
print("fc2 singular values", np.round(np.linalg.svd(Ac,compute_uv=False),4))
corr=Ac@Ac.T/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1))
np.set_printoptions(precision=2,linewidth=180,suppress=True)
print("centered row cosines\n",corr)
C=np.stack([Ac[g].mean(0) for g in groups])
print("group centered norms",np.linalg.norm(C,axis=1))
print("group cosine\n", C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print("fc1 bias",np.asarray(W["fc1_b"]))
print("fc1 row norms",np.linalg.norm(W["fc1_w"],axis=1))
