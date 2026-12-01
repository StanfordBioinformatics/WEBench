# WHY: Compare algebraic species contrasts and nuisance directions using weights only; no network is run.
import numpy as np
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
c = np.r_[np.full(8, 1/8), np.full(12, -1/12)]
v = c @ A
Ac = A - A.mean(0)
U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
B = A.copy()
B[:8] -= B[:8].mean(0)
B[8:] -= B[8:].mean(0)
G = B @ B.T
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Contrast sum / L1:", v.sum(), np.abs(v).sum())
print("Contrast spectral energy:", (Vt @ v)**2 / (v@v))
print("FC1 singular values:", np.linalg.svd(F, compute_uv=False))
print("FC1 row sums:", F.sum(1))
print("Contrast vs fc1 row-sum correlation:", np.corrcoef(v, F.sum(1))[0,1])
print("Group within-row squared norms:", np.mean(np.sum(B[:8]**2,1)), np.mean(np.sum(B[8:]**2,1)))
print("Within-group singular values:", np.linalg.svd(B, compute_uv=False))
for lam in [10., 3., 1., 0.5, 0.25, 0.1, 0.03]:
    # Tikhonov removal of components in within-species weight-difference directions.
    w = v - B.T @ np.linalg.solve(G + lam*np.eye(20), B@v)
    scale = np.linalg.norm(v) / np.linalg.norm(w)
    w *= scale
    # Recover the corresponding zero-sum source-row combination, including source biases.
    alpha = np.linalg.lstsq(Ac.T, w, rcond=1e-10)[0]
    print("\nlambda",lam, "cosine with mean", w@v/(np.linalg.norm(w)*np.linalg.norm(v)))
    print("row coefficients:",alpha)
    print("centered row overlaps:",Ac@w)
    print("bias via source affine rows:",alpha@b)
print("\nOriginal source column norms:", np.linalg.norm(Ac,axis=0))
print("Original mean contrast:", v)
