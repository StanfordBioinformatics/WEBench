# WHY: Inspect supplied weights and paired-breed geometry without running the network.
import numpy as np
print("keys:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
print("fc2 weight range:", A.min(), A.max())
print("fc2 biases:", b)
print("row norms:", np.linalg.norm(A, axis=1))
print("positive fraction per row:", np.mean(A > 0, axis=1))
print("column mean norm:", np.linalg.norm(A.mean(axis=0)))
print("fc1 weight/bias stats:", [(k, np.min(W[k]), np.max(W[k]), np.mean(W[k]), np.std(W[k])) for k in ["fc1_w","fc1_b"]])
for c, (i,j) in enumerate(pairs):
    u, v = A[i], A[j]
    print(c, (i,j), "cos", np.dot(u,v)/np.linalg.norm(u)/np.linalg.norm(v),
          "norms mean/max", np.linalg.norm((u+v)/2), np.linalg.norm(np.maximum(u,v)),
          "sums mean/max", ((u+v)/2).sum(), np.maximum(u,v).sum(),
          "bias mean/max", (b[i]+b[j])/2, max(b[i],b[j]))
np.savez("/work/source_head.npz", fc2_w=A, fc2_b=b, fc1_w=np.asarray(W["fc1_w"]), fc1_b=np.asarray(W["fc1_b"]))
