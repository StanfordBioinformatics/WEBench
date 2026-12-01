# WHY: Infer cell covariance from conv1 weights and stored BN1 statistics;
# this is weight-only linear algebra, with no images or network evaluations.
import numpy as np
D = np.load("/work/source_arrays.npz")
F = D["conv1_w"].reshape(96,12)
v = D["bn1_var"]
m = D["bn1_mean"]
H = np.array([[1,1,1,1],[1,-1,1,-1],
              [1,1,-1,-1],[1,-1,-1,1]], dtype=float)/2
np.set_printoptions(precision=7, suppress=True, linewidth=150)

def fit_bases(bases, name):
    bases = np.asarray(bases)
    A = np.einsum("oi,kij,oj->ok", F, bases, F)
    coeff, _, _, s = np.linalg.lstsq(A, v, rcond=None)
    cov = np.einsum("k,kij->ij", coeff, bases)
    pred = A @ coeff
    print(name, "parameters", len(bases), "condition", s[0]/s[-1],
          "RMSE", np.sqrt(np.mean((pred-v)**2)),
          "relative residual", np.linalg.norm(pred-v)/np.linalg.norm(v))
    print("covariance eigenvalues", np.linalg.eigvalsh(cov))
    return cov, bases, A, coeff

bases_full = []
for i in range(12):
    for j in range(i,12):
        E = np.zeros((12,12))
        E[i,j] = E[j,i] = 1
        bases_full.append(E)
full, _, _, _ = fit_bases(bases_full, "Unstructured")

bases_haar = []
for mode in range(4):
    for c in range(3):
        for d in range(c,3):
            E = np.zeros((3,3))
            E[c,d] = E[d,c] = 1
            bases_haar.append(np.kron(E, np.outer(H[mode],H[mode])))
haar, bases, A, coeff = fit_bases(bases_haar, "Stationary/Haar")
for mode in range(4):
    P = np.kron(np.eye(3), H[mode].reshape(1,4))
    K = P @ haar @ P.T
    print("mode", mode, "colour covariance:\n", K)
    print("eigenvalues", np.linalg.eigvalsh(K))

mu_full = np.linalg.lstsq(F,m,rcond=None)[0]
G = F.reshape(96,3,4).sum(2)
mu_rgb = np.linalg.lstsq(G,m,rcond=None)[0]
print("Full cell mean:\n", mu_full.reshape(3,2,2))
print("Stationary RGB mean", mu_rgb)
print("Mean fit RMSE full, stationary:",
      np.sqrt(np.mean((F@mu_full-m)**2)),
      np.sqrt(np.mean((G@mu_rgb-m)**2)))
print("Variance target RMS", np.sqrt(np.mean(v*v)))
np.savez("/work/covariance_analysis.npz", full=full, haar=haar,
         bases=bases, design=A, coeff=coeff, H=H,
         mu_full=mu_full, mu_rgb=mu_rgb)
