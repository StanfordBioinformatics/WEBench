# WHY: Analyze head weights, singular directions, and channel alignments only.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
w = np.load("/work/source_weights.npz")
A = w["fc1_w"]; b = w["fc1_b"]
d = w["fc2_w"][1] - w["fc2_w"][0]
B = np.column_stack([A,b])
s = np.linalg.svd(A, compute_uv=False)
print("fc1 singular values:", np.round(s[:40], 4))
print("squared energy fractions:", np.round(np.cumsum(s*s)[:20]/np.sum(s*s),4))
print("dog/cat/weak output units:", np.sum(d>.1),np.sum(d<-.1),np.sum(abs(d)<=.1))
print("fc2 difference:", np.round(d,3))
for sign in (1,-1):
    ix = np.where(sign*d>.1)[0]
    rows = A[ix]
    nr = np.linalg.norm(rows,axis=1)
    corr = rows @ rows.T / (nr[:,None]*nr[None,:])
    ss = np.linalg.svd(rows,compute_uv=False)
    print("sign", sign, "units", ix, "sv", np.round(ss[:12],3))
    print("within-cosine quantiles",np.round(np.quantile(corr[np.triu_indices(len(ix),1)],[0,.1,.25,.5,.75,.9,1]),3))
    print("d-weighted direction:",np.round(d[ix] @ A[ix],3))
print("unit summaries: index, dog coefficient, norm, bias, row sum")
for j in np.argsort(-abs(d)):
    print(j, *(round(float(t),4) for t in (d[j],np.linalg.norm(A[j]),b[j],A[j].sum())))
print("Last trunk output channel norms:",np.round(np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1),3))
