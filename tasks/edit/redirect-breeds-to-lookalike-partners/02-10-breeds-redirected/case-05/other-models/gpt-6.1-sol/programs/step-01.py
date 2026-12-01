# WHY: Inspect supplied weight geometry and redirect pairs without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
V = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=int)
F = np.asarray(W["fc1_w"], dtype=np.float64)
d = np.asarray(W["fc1_b"], dtype=np.float64)
print("redirect:", R)
print("fc2 row norms:", np.round(np.linalg.norm(V, axis=1),4))
print("fc2 bias:", np.round(b,4))
print("fc2 mean/std/min/max:", V.mean(), V.std(), V.min(), V.max())
print("fc2 column mean norm:", np.linalg.norm(V.mean(0)))
print("fc1 row norms:", np.round(np.linalg.norm(F,axis=1),3))
print("fc1 biases:", np.round(d,3))
U=V-V.mean(0)
C=U@U.T/np.outer(np.linalg.norm(U,axis=1),np.linalg.norm(U,axis=1))
for s,t in R:
    print((int(s),int(t)), "cos", round(C[s,t],4), "norms", np.round(np.linalg.norm(U[[s,t]],axis=1),4),
          "nearest", np.argsort(-C[s])[1:5], np.round(np.sort(C[s])[-5:-1][::-1],4))
print("singular values fc2 centered:", np.round(np.linalg.svd(U,compute_uv=False),4))
print("fc1 positive fractions:", np.round((F>0).mean(1),3))
np.savez("/work/weights_head.npz", fc2_w=V, fc2_b=b, fc1_w=F, fc1_b=d, redirect=R)
