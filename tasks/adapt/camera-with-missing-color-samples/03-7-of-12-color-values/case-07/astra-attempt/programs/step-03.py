# WHY: Recover input-moment estimates from supplied weight tensors alone.
# This solves algebraic BN moment constraints; it does not evaluate a network.
import numpy as np
from scipy.linalg import block_diag
S = np.load("/work/source_arrays.npz")
K = S["conv1_w"].reshape(96,12)
m, v = S["bn1_mean"], S["bn1_var"]
mu = np.linalg.lstsq(K, m, rcond=None)[0]
mu_rgb = np.linalg.lstsq(K.reshape(96,3,4).sum(axis=2), m, rcond=None)[0]
print("Recovered standardized mean per site:\n", mu.reshape(3,4))
print("Stationary RGB mean:", mu_rgb, "pixel mean:", .5+.25*mu_rgb)
print("Mean relative residuals: full",
      np.linalg.norm(K@mu-m)/np.linalg.norm(m), "stationary",
      np.linalg.norm(K@np.repeat(mu_rgb,4)-m)/np.linalg.norm(m))
print("BN1 variance range:", np.percentile(v,[0,25,50,75,100]))

# Spatial Walsh basis: DC, horizontal, vertical, checkerboard.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]], dtype=float)/2
bases, labels = [], []
for s in range(4):
    for c in range(3):
        for d in range(c,3):
            E = np.zeros((3,3))
            E[c,d] = E[d,c] = 1
            bases.append(np.kron(E, np.outer(H[s],H[s])))
            labels.append((s,c,d))
bases = np.array(bases)
D = np.einsum("oi,pij,oj->op", K, bases, K)
theta = np.linalg.lstsq(D/v[:,None], np.ones(96), rcond=None)[0]
C = np.einsum("p,pij->ij",theta,bases)
pred_v = np.einsum("oi,ij,oj->o",K,C,K)
print("Structured covariance constraint relative RMS:",
      np.sqrt(np.mean(((pred_v-v)/v)**2)))
print("Structured covariance eigenvalues:", np.linalg.eigvalsh(C))
mode_cov = []
for s in range(4):
    T = np.kron(np.eye(3), H[s].reshape(1,4))
    Cs = T@C@T.T
    mode_cov.append(Cs)
    print("Spatial mode", s, "color covariance:\n", Cs)
    print("eigenvalues:",np.linalg.eigvalsh(Cs))

# Unstructured algebraic estimate, for diagnosis of the moment constraints.
full_basis = []
for i in range(12):
    for j in range(i,12):
        E = np.zeros((12,12)); E[i,j] = E[j,i] = 1
        full_basis.append(E)
full_basis = np.array(full_basis)
Df = np.einsum("oi,pij,oj->op", K, full_basis, K)
tf = np.linalg.lstsq(Df/v[:,None],np.ones(96),rcond=None)[0]
Cf = np.einsum("p,pij->ij",tf,full_basis)
print("Unstructured covariance eigenvalues:",np.linalg.eigvalsh(Cf))
print("Unstructured relative constraint RMS:",
      np.sqrt(np.mean(((np.einsum("oi,ij,oj->o",K,Cf,K)-v)/v)**2)))
np.savez("/work/moment_analysis.npz", mu=mu, mu_rgb=mu_rgb,
         covariance=C, mode_cov=np.array(mode_cov), H=H,
         covariance_unstructured=Cf)
