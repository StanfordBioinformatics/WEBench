# WHY: Inspect supplied weight tensors and paired-breed head geometry without running the network.
import numpy as np
print("Tensors:", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()),
          "mean", a.mean(), "std", a.std())
pairs = np.array([[3,4],[8,9],[16,19],[6,7],[13,14],
                  [1,5],[12,18],[10,11],[0,2],[15,17]])
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 biases:", b)
print("row norms:", np.linalg.norm(A, axis=1))
for k, (i,j) in enumerate(pairs):
    u,v = A[i],A[j]
    print("class", k, "breeds", (i,j),
          "cosine", np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)),
          "mean norm", np.linalg.norm((u+v)/2),
          "difference norm", np.linalg.norm(u-v),
          "maximum norm", np.linalg.norm(np.maximum(u,v)))
print("fc1 positive bias count:", np.sum(np.asarray(W["fc1_b"]) > 0))
