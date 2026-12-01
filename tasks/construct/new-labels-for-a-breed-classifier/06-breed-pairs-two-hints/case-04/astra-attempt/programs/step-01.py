# WHY: Inspect supplied weight tensors and paired breed classifiers without running the network.
import numpy as np
from pathlib import Path

print("Tensors:", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"):
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std())
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.array([[8,9],[4,5],[3,7],[0,1],[11,12],
                  [15,16],[2,6],[10,13],[14,19],[17,18]])
C = A - A.mean(axis=0, keepdims=True)
print("Output biases:", b)
print("Raw row norms:", np.linalg.norm(A, axis=1))
print("Centered row norms:", np.linalg.norm(C, axis=1))
print("Mean-row norm:", np.linalg.norm(A.mean(axis=0)))
for k, (i,j) in enumerate(pairs):
    cosine = np.dot(C[i],C[j])/(np.linalg.norm(C[i])*np.linalg.norm(C[j]))
    print("pair", k, (int(i),int(j)), "centered cosine", round(float(cosine),4),
          "mean norm", round(float(np.linalg.norm((C[i]+C[j])/2)),4),
          "difference norm", round(float(np.linalg.norm(C[i]-C[j])),4),
          "max norm", round(float(np.linalg.norm(np.maximum(C[i],C[j]))),4))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weight_inspection.npz", A=A, b=b,
         F=np.asarray(W["fc1_w"], dtype=np.float64),
         f=np.asarray(W["fc1_b"], dtype=np.float64), pairs=pairs)
