# WHY: Compare output-unit weight directions and their linear contractions with earlier weights; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
W = np.load("/work/source_weights.npz")
def cos(a):
    n=np.linalg.norm(a,axis=1)
    return (a@a.T)/np.outer(n,n)
A=W["fc2_w"]
print("fc2 cosine\n", cos(A))
print("fc2 centered cosine\n",cos(A-A.mean(0)))
B=(A-A.mean(0))@W["fc1_w"]
print("fc2 fc1 cosine\n",cos(B))
print("fc2 fc1 positive fc1 cosine\n",cos((A-A.mean(0))@np.maximum(W["fc1_w"],0)))
print("fc2 fc1 norms",np.linalg.norm(B,axis=1))
print("head singular values", np.linalg.svd(A-A.mean(0),compute_uv=False))
for i in range(8):
    print("unit",i,"largest head entries",np.argsort(A[i])[-16:],
          "smallest",np.argsort(A[i])[:8])
np.savez("/work/head_geometry.npz", head=B)
