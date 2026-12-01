# WHY: Compare output-row geometry under weight-derived metrics and inspect fc1 structure.
# These are tensor products and decompositions, not activations for any input.
import numpy as np
V = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
A = np.asarray(W["fc1_w"], dtype=np.float64)
C = V - V.mean(axis=0)
R = np.asarray(W["redirect"], dtype=int)
print("output row sums", np.round(C.sum(axis=1), 4))
print("fc1 row-sum quantiles", np.quantile(A.sum(axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles", np.quantile(np.linalg.norm(A,axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc2 column norm quantiles", np.quantile(np.linalg.norm(C,axis=0), [0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values", np.round(np.linalg.svd(A,compute_uv=False),3))
for name,G in [
    ("euclidean", C@C.T),
    ("fc1 pullback", (C@A)@(C@A).T),
    ("positive fc2", np.maximum(C,0)@np.maximum(C,0).T),
]:
    print("\n",name)
    for s,t in R:
        K=G[np.ix_([s,t],[s,t])]
        coef=np.linalg.solve(K,np.diag(K))
        print((s,t), "cos", round(G[s,t]/np.sqrt(G[s,s]*G[t,t]),4),
              "merge coefficients", np.round(coef,4))
print("\nfc1 row sum, row norm, fc2 column norm, fc1 bias")
for j in np.argsort(A.sum(axis=1)):
    print(j, *np.round([A[j].sum(), np.linalg.norm(A[j]), np.linalg.norm(C[:,j]), W["fc1_b"][j]],4))
