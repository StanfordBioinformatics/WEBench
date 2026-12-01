# WHY: Inspect head-weight statistics without evaluating the network on any input.
import numpy as np
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
B = np.asarray(W["fc1_w"])
d = np.asarray(W["fc1_b"])
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("fc2 per row: bias, mean, std, norm, min, max, fraction positive")
for j in range(12):
    v=A[j]
    print(j, b[j], v.mean(), v.std(), np.linalg.norm(v), v.min(), v.max(), (v>0).mean())
print("fc2 row cosine similarities")
print((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("fc1 bias range:",d.min(),d.mean(),d.max())
print("fc1 column means:",B.mean(axis=0))
np.savez("/work/head.npz", A=A,b=b,B=B,d=d)
