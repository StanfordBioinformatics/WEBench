# WHY: Inspect supplied weights and breed-pair geometry without evaluating the network.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
pairs = np.array([[6,8],[13,15],[7,18],[2,4],[12,17],
                  [11,19],[14,16],[3,5],[9,10],[0,1]])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
C = A - A.mean(axis=0, keepdims=True)
cos = C@C.T / np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("fc2 biases:", np.round(b,4))
print("fc2 row norms:", np.round(np.linalg.norm(A,axis=1),4))
print("centered pair cosines:", np.round(cos[pairs[:,0], pairs[:,1]],4))
print("centered cosine matrix:\n", np.round(cos,2))
print("fc1 row norms:", np.round(np.linalg.norm(W["fc1_w"],axis=1),3))
print("fc1 biases:", np.round(W["fc1_b"],3))
np.savez("/work/supplied_head.npz", fc1_w=W["fc1_w"], fc1_b=W["fc1_b"],
         fc2_w=A, fc2_b=b, pairs=pairs)
