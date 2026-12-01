# WHY: Measure class-row relationships and weight-derived directions that may reveal visual groupings.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
W = np.load("/work/weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = W["fc2_w"]
C = F - F.mean(axis=0)
def cosine(X):
    return X @ X.T / np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print("fc2 bias", W["fc2_b"])
print("fc2 norms", np.linalg.norm(F,axis=1))
print("centered fc2 cosines\n", cosine(C))
print("fc2 cluster order", leaves_list(linkage(C, method="ward")))
D = C @ W["fc1_w"]
print("head-product cosines\n", cosine(D))
print("head-product cluster order", leaves_list(linkage(D, method="ward")))
print("head-product top channels:")
for u in range(12):
    idx=np.argsort(D[u])
    print(u,"positive",list(zip(idx[-8:][::-1],np.round(D[u,idx[-8:][::-1]],3))),
          "negative",list(zip(idx[:5],np.round(D[u,idx[:5]],3))))
np.savez("/work/head_analysis.npz", C=C, D=D)
