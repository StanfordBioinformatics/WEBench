# WHY: Measure species-direction alignment and nuisance variation using only fc1/fc2 weights.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
v = A[:6].mean(0) - A[6:].mean(0)
D = A.copy()
D[:6] -= A[:6].mean(0)
D[6:] -= A[6:].mean(0)
Ac = A - A.mean(0)
U, s, Vt = np.linalg.svd(F, full_matrices=False)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("species bias difference:", b[:6].mean() - b[6:].mean())
print("species coefficient sum:", v.sum())
print("species coefficients:", v)
print("fc1 row sums:", F.sum(1))
print("fraction of species squared norm in top fc1 left singular directions:")
for k in [1,2,3,4,5,6,7,8,10,12,16,20,32,64,128]:
    print(k, np.sum((U[:,:k].T @ v)**2) / (v @ v))
print("Top fc1 singular values and species projections:")
print(np.column_stack([s[:20], (U.T @ v)[:20]]))
print("centered class-row projections:", Ac @ v)
print("within-species singular values:", np.linalg.svd(D, compute_uv=False))
print("within-species relative response norm:", np.linalg.norm(D @ v) / np.linalg.norm(v))
print("head feature column norms:", np.linalg.norm(Ac, axis=0))
print("correlations: species and fc1 row sum; column norm and fc1 row norm",
      np.corrcoef(v, F.sum(1))[0,1],
      np.corrcoef(np.linalg.norm(Ac, axis=0), np.linalg.norm(F,axis=1))[0,1])
G = D.T @ D
for lam in [0, .05, .1, .2, .5, 1, 2, 5, 10]:
    u = np.linalg.solve(np.eye(128) + lam*G, v)
    u *= (u @ v) ** -1 * (v @ v)
    print("shrink", lam, "norm", np.linalg.norm(u),
          "cos", np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)),
          "centered projections", np.round(Ac @ u, 4))
