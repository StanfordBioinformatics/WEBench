# WHY: Inspect identifiability and solve the linear equations for the supplied first-layer population moments; no network inputs are evaluated.
import numpy as np
import os
print("Weight keys:", list(W.keys()))
A = np.asarray(W["W1"])
d = A.shape[1]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
B = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
sm = np.linalg.svd(A, compute_uv=False)
sc = np.linalg.svd(B, compute_uv=False)
mu, _, rm, _ = np.linalg.lstsq(A, W["m1"]-W["b1"], rcond=None)
s, _, rc, _ = np.linalg.lstsq(B, W["v1"], rcond=None)
Sigma = np.zeros((d,d), dtype=np.float64)
for value,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = value
print("Mean rank and singular values:", rm, sm)
print("Covariance rank:", rc, "of", len(pairs))
print("Covariance design singular values:", sc)
print("Mean max residual:", np.max(np.abs(A@mu-(W["m1"]-W["b1"]))))
print("Variance max residual:", np.max(np.abs(B@s-W["v1"]))))
print("mu:", mu)
print("Sigma:", Sigma)
print("Covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
os.makedirs("/work", exist_ok=True)
np.savez("/work/first_moments.npz", mu=mu, Sigma=Sigma, pairs=np.array(pairs), B=B)
