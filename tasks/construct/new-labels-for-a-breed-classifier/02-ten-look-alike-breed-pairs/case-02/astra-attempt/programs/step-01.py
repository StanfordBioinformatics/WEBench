# WHY: Inspect supplied weight statistics and the geometry of the ten prescribed breed pairs.
import numpy as np
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
print("W type:", type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A - A.mean(axis=0)
bc = b-b.mean()
norms = np.linalg.norm(Ac,axis=1)
cos = Ac @ Ac.T / np.outer(norms,norms)
np.set_printoptions(precision=4, linewidth=180, suppress=True)
print("Centered head norms:", norms)
print("Head biases:", b)
print("Centered head cosines:\n", cos)
print("Pair (cosine, mean norm, difference norm, mean bias):")
for i,j in pairs:
    print((i,j), cos[i,j],np.linalg.norm((Ac[i]+Ac[j])/2),
          np.linalg.norm(Ac[i]-Ac[j]),(bc[i]+bc[j])/2)
print("fc1 singular values:", np.linalg.svd(W["fc1_w"],compute_uv=False))
print("fc1 biases:", W["fc1_b"])
