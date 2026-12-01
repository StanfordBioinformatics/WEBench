# WHY: Compare analytic weight-space contrasts; no inputs, activations, or network outputs are used.
import numpy as np
D = np.load("/work/weight_analysis.npz")
A, b = D["A"], D["b"]
C = A-A.mean(axis=0)
s = np.r_[np.ones(10), -np.ones(10)]
m = C.T @ (s/10)
G = C @ C.T
U, sv, Vt = np.linalg.svd(C, full_matrices=False)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("First four left singular vectors (breed coordinates):")
print(U[:,:4])
print("Mean contrast signed alignments:", s*(C@m)/np.linalg.norm(m))
tau = np.trace(G)/20
print("Mean squared centered row norm:", tau)
for lam in [4*tau, 2*tau, tau, 0.5*tau, 0.25*tau]:
    coeff = np.linalg.solve(G+lam*np.eye(20),s)
    coeff -= coeff.mean()
    coeff *= 2 / (s @ coeff)
    v = C.T @ coeff
    v *= np.linalg.norm(m)/np.linalg.norm(v)
    margins = s*(C@v)/np.linalg.norm(v)
    raw_v = C.T @ coeff
    bias = (coeff@b)*np.linalg.norm(m)/np.linalg.norm(raw_v)
    print("\nregularizer", lam)
    print("cosine with mean:", v@m/np.linalg.norm(m)**2, "bias:", bias)
    print("signed coefficients:", s*coeff)
    print("signed weight alignments:", margins)
    print("alignment min/mean/std:", margins.min(),margins.mean(),margins.std())
pc = Vt[1] * np.sign(U[:,1]@s)
print("\nSecond right singular direction, signed alignments:", s*(C@pc))
print("Second direction cosine with mean:", pc@m/np.linalg.norm(m))
