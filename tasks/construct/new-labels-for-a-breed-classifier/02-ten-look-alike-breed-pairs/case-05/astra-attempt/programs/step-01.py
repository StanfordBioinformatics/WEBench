# WHY: Inspect weight-only geometry to choose an analytic breed-pair merging rule.
import numpy as np

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
pairs = np.array([[13,17],[1,5],[8,9],[10,11],[0,4],
                  [12,19],[6,7],[2,3],[15,18],[14,16]])
Ac = A - A.mean(axis=0)
print("Head row norms:", np.round(np.linalg.norm(A, axis=1), 5))
print("Head biases:", np.round(b, 5))
print("Head common row norm:", np.linalg.norm(A.mean(axis=0)))
print("Centered head singular values:", np.round(np.linalg.svd(Ac, compute_uv=False), 5))
print("Pair: centered cosine, mean norm, half-difference norm, biases")
for i,j in pairs:
    cosine = Ac[i]@Ac[j]/(np.linalg.norm(Ac[i])*np.linalg.norm(Ac[j]))
    print((int(i),int(j)), np.round([cosine, np.linalg.norm((Ac[i]+Ac[j])/2),
                                   np.linalg.norm((Ac[i]-Ac[j])/2), b[i],b[j]], 6))
print("fc1 stats: weight mean/std/min/max", F.mean(),F.std(),F.min(),F.max())
print("fc1 bias:", np.round(fb,4))
print("fc1 singular values:", np.round(np.linalg.svd(F,compute_uv=False),4))
print("fc2 column norms:", np.round(np.linalg.norm(Ac,axis=0),4))
