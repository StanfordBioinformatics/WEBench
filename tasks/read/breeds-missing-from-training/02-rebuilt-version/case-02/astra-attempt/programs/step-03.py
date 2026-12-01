# WHY: Test the stability of a weight-only bias/color diagnostic under nuisance-bias assumptions.
import numpy as np
D = np.load("/work/weight_copy.npz")
w, b = D["conv1_w"], D["conv1_b"]
# Account algebraically for the fraction of valid kernel positions under the stated padding.
fy = np.array([31/32, 1, 1])
fx = np.array([31/32, 31/32, 1, 1, 31/32])
A = np.einsum("ocij,i,j->oc", w, fy, fx)
norm = np.linalg.norm(w.reshape(32,-1), axis=1)
for name, extra in [
    ("no nuisance term", np.empty((32,0))),
    ("common bias term", np.ones((32,1))),
    ("common and norm-dependent bias", np.column_stack([np.ones(32), norm])),
]:
    M = np.column_stack([A, extra])
    coef = np.linalg.lstsq(M, -b, rcond=None)[0]
    residual = M @ coef + b
    estimates = []
    for leave in range(32):
        keep = np.arange(32) != leave
        estimates.append(np.linalg.lstsq(M[keep], -b[keep], rcond=None)[0][:3])
    estimates = np.asarray(estimates)
    print(name)
    print("  RGB diagnostic:", coef[:3])
    print("  pixel-scale interpretation under this approximation:", 0.5 + 0.25*coef[:3])
    print("  residual RMS:", np.sqrt(np.mean(residual**2)))
    print("  leave-one-filter-out range:", estimates.min(0), estimates.max(0))
print("These are weight diagnostics, not measured image statistics or breed probabilities.")
