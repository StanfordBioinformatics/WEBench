# WHY: Compute only weight products, norms, and sign statistics to assess possible analytic merge geometry.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
D = np.load("/work/head_weights.npz")
A,b,F,fb,R = (D[k] for k in ["A","b","F","fb","redirect"])
C = A - A.mean(axis=0)
K = C @ C.T
P = F @ F.T
Kf = C @ P @ C.T
print("fc1 singular values:", np.linalg.svd(F, compute_uv=False))
print("fc1 row sums:", F.sum(axis=1))
print("centered output row positive and negative norms:")
for i in range(20):
    print(i, np.linalg.norm(np.maximum(C[i],0)), np.linalg.norm(np.minimum(C[i],0)))
print("pair geometry: s,t, cos(C), cos(CF), sum norm, average norm, own-direction equalizing coefficients")
for s,t in R:
    inds = [s,t]
    G = K[np.ix_(inds,inds)]
    co = np.linalg.solve(G, np.diag(G))
    print(s,t, K[s,t]/np.sqrt(K[s,s]*K[t,t]), Kf[s,t]/np.sqrt(Kf[s,s]*Kf[t,t]),
          np.linalg.norm(C[s]+C[t]), np.linalg.norm((C[s]+C[t])/2), co)
print("backprojected cosine:")
print(Kf / np.sqrt(np.outer(Kf.diagonal(),Kf.diagonal())))
print("centered-row sums:", C.sum(axis=1))
print("bias/row-norm-squared correlation:", np.corrcoef(b, K.diagonal())[0,1])
print("fc1/output per-channel norm correlation:", np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1])
