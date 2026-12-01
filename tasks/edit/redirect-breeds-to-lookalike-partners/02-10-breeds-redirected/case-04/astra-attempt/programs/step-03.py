# WHY: Measure weight-only pair geometry and fc1 row correlations; no activations are computed.
import numpy as np
A = np.asarray(W["fc2_w"])
A = A - A.mean(axis=0)
F = np.asarray(W["fc1_w"])
R = np.asarray(W["redirect"], dtype=int)
M = (A[R[:,0]] + A[R[:,1]]) / 2
D = (A[R[:,0]] - A[R[:,1]]) / 2
print("pair order", R.tolist())
print("pair mean norms", np.round(np.linalg.norm(M, axis=1), 4))
print("pair difference norms", np.round(np.linalg.norm(D, axis=1), 4))
print("difference singular values", np.round(np.linalg.svd(D, compute_uv=False), 4))
print("mean/difference inner products\n", np.round(M @ D.T, 3))
print("fc2 mean range", np.min(W["fc2_w"].mean(axis=0)), np.max(W["fc2_w"].mean(axis=0)))
print("fc2 positive fractions by row", np.round((W["fc2_w"] > 0).mean(axis=1), 3))
print("centered fc2 row sums", np.round(A.sum(axis=1), 3))
print("centered fc2 positive sums", np.round(np.maximum(A,0).sum(axis=1), 3))
print("pair coefficientwise-max sums", np.round(np.maximum(A[R[:,0]],A[R[:,1]]).sum(axis=1), 3))
print("fc1 row sum percentiles", np.percentile(F.sum(axis=1), [0,10,25,50,75,90,100]))
K = F @ F.T
Kn = K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
print("fc1 off-diagonal cosine percentiles", np.percentile(Kn[~np.eye(128,dtype=bool)], [0,1,10,25,50,75,90,99,100]))
print("fc1-fc2 column norm correlation", np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(A,axis=0))[0,1])
print("fc1 row sum / fc2 row mean correlation", np.corrcoef(F.sum(axis=1),W["fc2_w"].mean(axis=0))[0,1])
print("mean row norms after soft removal")
for lam in [0,0.5,1,2,4,8,16]:
    P = np.eye(128)-D.T@np.linalg.solve(D@D.T+np.eye(10)/(lam if lam else 1e-12),D)
    Z = M @ P
    print(lam, np.round(np.linalg.norm(Z,axis=1),3), "relative change", round(np.linalg.norm(Z-M)/np.linalg.norm(M),3))
