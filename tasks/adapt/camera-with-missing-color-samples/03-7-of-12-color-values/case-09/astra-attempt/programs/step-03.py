# WHY: Recover patch mean/covariance algebraically from supplied weight tensors
# and stored BN statistics; this is a weights-only calculation.
import numpy as np
from scipy.linalg import hadamard
Z = np.load("/work/source_weights.npz")
K = Z["conv1_w"].reshape(96, 3, 4)
mu_op = K.sum(axis=2)
mu = np.linalg.lstsq(mu_op, Z["bn1_mean"], rcond=None)[0]
mean_resid = mu_op @ mu - Z["bn1_mean"]
print("Estimated standardized RGB mean:", mu)
print("Mean residual RMS:", np.sqrt(np.mean(mean_resid**2)))
print("Stored mean RMS:", np.sqrt(np.mean(Z["bn1_mean"]**2)))

H = hadamard(4).astype(float) / 2
KH = np.einsum("ocs,ms->ocm", K, H)
basis = []
labels = []
for m in range(4):
    for c in range(3):
        for d in range(c, 3):
            B = np.zeros((4,3,3))
            B[m,c,d] = 1
            B[m,d,c] = 1
            basis.append(B)
            labels.append((m,c,d))
basis = np.array(basis)
A = np.einsum("ocm,pmcd,odm->op", KH, basis, KH)
v = Z["bn1_var"]
for name, wt in [("absolute", np.ones(96)), ("relative", 1/v)]:
    theta = np.linalg.lstsq(A * wt[:,None], v * wt, rcond=None)[0]
    S = np.einsum("p,pmcd->mcd", theta, basis)
    pred = A @ theta
    print("\n", name, "variance fit:")
    print("RMS relative residual:", np.sqrt(np.mean(((pred-v)/v)**2)))
    print("RMS absolute residual:", np.sqrt(np.mean((pred-v)**2)))
    for m in range(4):
        print("mode", m, "covariance:\n", S[m])
        print("eigenvalues:", np.linalg.eigvalsh(S[m]))
np.savez("/work/covariance_equations.npz", A=A, basis=basis, H=H, mu=mu)
