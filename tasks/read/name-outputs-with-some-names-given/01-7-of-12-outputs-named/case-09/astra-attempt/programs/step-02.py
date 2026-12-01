# WHY: Compare class directions using only products and decompositions of weight tensors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
def cosine(X):
    Q=X@X.T
    return Q/np.maximum(np.sqrt(np.outer(np.diag(Q),np.diag(Q))),1e-20)
def report(name,X):
    print(name)
    print(cosine(X))
for name, X in [
    ("fc2 @ fc1",F@B),
    ("class-centered fc2 @ fc1",(F-F.mean(0))@B),
    ("positive fc2 @ fc1",np.maximum(F,0)@B),
    ("positive fc2 @ positive fc1",np.maximum(F,0)@np.maximum(B,0)),
    ("fc2 @ fc1 @ conv6 kernels", F@B@C),
    ("positive fc2 @ fc1 @ conv6 kernels",np.maximum(F,0)@B@C)
]:
    report(name,X)
print("fc1 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 positive counts",(F>0).sum(1))
print("fc2 row sums",F.sum(1))
print("largest fc2 entries per unit")
for u in range(12):
    ids=np.argsort(F[u])[-12:][::-1]
    print(u, list(zip(ids.tolist(),F[u,ids].round(3).tolist())))
