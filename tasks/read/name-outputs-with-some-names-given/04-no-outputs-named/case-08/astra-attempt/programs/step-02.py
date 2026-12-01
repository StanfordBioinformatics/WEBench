# WHY: Measure output-row geometry and weight-only channel connectivity.
import numpy as np
from scipy.spatial.distance import squareform, pdist
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
Ac=A-A.mean(axis=0)
def corr(M):
    M=M-M.mean(axis=0)
    return M@M.T/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1))
for title,M in [("fc2",A),("fc2 x fc1",Ac@B),
                ("positive fc2 x positive fc1",np.maximum(Ac,0)@np.maximum(B,0))]:
    print("\n",title,"row norms:",np.linalg.norm(M,axis=1))
    print("cosine after column centering:\n",corr(M))
    C=corr(M); np.fill_diagonal(C,-2)
    print("closest units:",np.argsort(-C,axis=1)[:,:4])
print("fc2 biases:",W["fc2_b"])
print("fc2 row means:",A.mean(axis=1))
print("fc2 positive counts:",(A>0).sum(axis=1))
print("\nFirst-layer channel summaries:")
K=np.asarray(W["conv1_w"])
for i,k in enumerate(K):
    dc=k.sum(axis=(1,2))
    chrom=k-k.mean(axis=0,keepdims=True)
    print(i, "RGB sums",dc, "norm",np.linalg.norm(k),
          "chromatic fraction",np.linalg.norm(chrom)/np.linalg.norm(k),
          "bias",W["conv1_b"][i])
