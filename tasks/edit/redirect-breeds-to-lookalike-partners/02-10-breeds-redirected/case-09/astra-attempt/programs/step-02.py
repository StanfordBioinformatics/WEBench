# WHY: Compare weight-only merge geometries and inspect incoming/outgoing feature structure.
import numpy as np
V = np.asarray(W["fc2_w"])
V = V - V.mean(axis=0, keepdims=True)
F = np.asarray(W["fc1_w"])
R = np.asarray(W["redirect"], dtype=int)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("fc2 singular values:", np.linalg.svd(V, compute_uv=False))
print("fc1 row sums:", F.sum(axis=1))
print("fc1 column sums range:", np.min(F.sum(axis=0)), np.median(F.sum(axis=0)), np.max(F.sum(axis=0)))
print("fc2 column max:", V.max(axis=0))
print("fc2 column min:", V.min(axis=0))
S = (V[R[:,0]] + V[R[:,1]]) / 2
D = (V[R[:,0]] - V[R[:,1]]) / 2
M = S + np.abs(D)
print("pair [source,target], mean norm, contrast norm, mean sum, max sum, max norm")
for i,p in enumerate(R):
    print(p, np.linalg.norm(S[i]), np.linalg.norm(D[i]), S[i].sum(), M[i].sum(), np.linalg.norm(M[i]))
print("incoming/outgoing norm correlation:", np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(V,axis=0))[0,1])
print("incoming row-sum / outgoing max correlation:", np.corrcoef(F.sum(axis=1),V.max(axis=0))[0,1])
print("fraction positive in centered outgoing:", np.mean(V>0))
print("pair-mean Gram:\n", S@S.T)
# These are products of supplied weight matrices, not activations for an input.
C = F@F.T
C /= np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("incoming neuron cosine percentiles:", np.quantile(C[np.triu_indices(128,1)], [0,.01,.1,.5,.9,.99,1]))
print("outgoing vs incoming cosine correlation:", np.corrcoef((V.T@V)[np.triu_indices(128,1)], C[np.triu_indices(128,1)])[0,1])
