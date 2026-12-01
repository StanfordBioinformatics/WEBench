# WHY: Infer patch moments algebraically from conv1 weights and stored BN1 statistics.
# These are weight-only moment equations, not evaluations on specific inputs.
import numpy as np
from scipy.linalg import block_diag
np.set_printoptions(precision=6, suppress=True, linewidth=150)
S = np.load("/work/source_weights.npz")
F = S["conv1_w"].reshape(96,12)
m = S["bn1_mean"]
v = S["bn1_var"]
Fs = F.reshape(96,3,4).sum(axis=2)
mu3 = np.linalg.lstsq(Fs, m, rcond=None)[0]
mu12 = np.linalg.lstsq(F, m, rcond=None)[0]
print("stationary RGB mean (standardised):", mu3)
print("stationary RGB mean (pixel units):", .25*mu3+.5)
print("unconstrained mean by RGB/site:\n", mu12.reshape(3,4))
print("mean residual RMS stationary/full:",
      np.mean((Fs@mu3-m)**2)**.5, np.mean((F@mu12-m)**2)**.5)

H = np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]], float)/2
basis = []
labels = []
for s in range(4):
    for c in range(3):
        for d in range(c,3):
            C = np.zeros((3,3))
            C[c,d] = C[d,c] = 1
            basis.append(np.kron(C, np.outer(H[s],H[s])))
            labels.append((s,c,d))
basis = np.array(basis)
B = np.einsum("oi,kij,oj->ok", F, basis, F)
for exponent in [0., .5, 1.]:
    scale = np.maximum(v, .01)**exponent
    theta = np.linalg.lstsq(B/scale[:,None], v/scale, rcond=None)[0]
    C = np.einsum("k,kij->ij",theta,basis)
    pred = B@theta
    print("\nvariance weighting exponent:", exponent, "design condition:", np.linalg.cond(B/scale[:,None]))
    print("relative RMS residual:", np.mean(((pred-v)/v)**2)**.5, "absolute RMS:", np.mean((pred-v)**2)**.5)
    for s in range(4):
        T = np.kron(np.eye(3), H[s:s+1])
        Cs = T@C@T.T
        print("mode", s, "covariance:\n", Cs, "eigenvalues:", np.linalg.eigvalsh(Cs))
    print("same-pixel covariance:\n", C[np.ix_([0,4,8],[0,4,8])])
    print("R spatial correlation:\n", C[:4,:4]/np.sqrt(np.outer(np.diag(C[:4,:4]), np.diag(C[:4,:4]))))
np.savez("/work/moment_system.npz", F=F, m=m, v=v, mu3=mu3, H=H, basis=basis, B=B)
