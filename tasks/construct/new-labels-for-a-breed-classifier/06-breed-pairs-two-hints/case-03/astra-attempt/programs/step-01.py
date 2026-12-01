# WHY: Inspect supplied weight tensors and the geometry of the requested breed pairs.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k, v in W.items()])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
c = np.asarray(W["fc1_b"], dtype=np.float64)
pairs = np.array([[16,18],[1,5],[14,19],[6,7],[2,3],
                  [8,11],[12,13],[0,4],[15,17],[9,10]])
Ac = A - A.mean(axis=0, keepdims=True)
print("fc2 overall min/max/mean/std:", A.min(), A.max(), A.mean(), A.std())
print("unit | bias | row mean | norm | centered norm")
for i in range(20):
    print(i, *np.round([b[i], A[i].mean(), np.linalg.norm(A[i]),
                        np.linalg.norm(Ac[i])], 5))
print("pair | raw cosine | centered cosine | difference norm | max-row norm")
for i,j in pairs:
    print((int(i),int(j)), *np.round([
        A[i] @ A[j] / (np.linalg.norm(A[i])*np.linalg.norm(A[j])),
        Ac[i] @ Ac[j] / (np.linalg.norm(Ac[i])*np.linalg.norm(Ac[j])),
        np.linalg.norm(A[i]-A[j]), np.linalg.norm(np.maximum(Ac[i],Ac[j]))
    ], 5))
print("fc2 column means percentiles:", np.percentile(A.mean(axis=0), [0,10,25,50,75,90,100]))
print("fc1 bias percentiles:", np.percentile(c, [0,10,25,50,75,90,100]))
print("fc1 row norm percentiles:", np.percentile(np.linalg.norm(F,axis=1), [0,10,25,50,75,90,100]))
np.savez("/work/head_inspection.npz", A=A, b=b, F=F, c=c, pairs=pairs)
