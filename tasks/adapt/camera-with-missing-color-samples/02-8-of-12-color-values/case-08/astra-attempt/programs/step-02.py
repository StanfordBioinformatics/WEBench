# WHY: Recover local input moments algebraically from supplied conv1 and BN1 arrays.
# This is a weights-only calculation; no inputs, outputs, or activations are generated.
import numpy as np
D = np.load("/work/source_arrays.npz")
K = D["conv1_w"].reshape(96,12)
v = D["bn1_var"]
m = D["bn1_mean"]
mu_full = np.linalg.lstsq(K, m, rcond=None)[0]
Kdc = K.reshape(96,3,4).sum(axis=2)
mu_rgb = np.linalg.lstsq(Kdc, m, rcond=None)[0]
print("Mean per RGB/site:\n", mu_full.reshape(3,4))
print("Stationary RGB mean:", mu_rgb)
print("Mean residual RMS full/stationary:", np.sqrt(np.mean((K@mu_full-m)**2)),
      np.sqrt(np.mean((Kdc@mu_rgb-m)**2)))

basis = []
for i in range(12):
    for j in range(i,12):
        E = np.zeros((12,12))
        E[i,j] = E[j,i] = 1.
        basis.append(E)
basis = np.stack(basis)
A = np.einsum("ni,kij,nj->nk", K,basis,K)
coef = np.linalg.lstsq(A,v,rcond=None)[0]
Cfull = np.einsum("k,kij->ij",coef,basis)
print("Full covariance fit condition:", np.linalg.cond(A))
print("Full covariance eigenvalues:", np.linalg.eigvalsh(Cfull))
print("Full fit absolute/relative RMS:", np.sqrt(np.mean((A@coef-v)**2)),
      np.sqrt(np.mean(((A@coef-v)/v)**2)))

# Orthonormal 2x2 spatial modes: DC, horizontal, vertical, diagonal.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
sbasis = []
for s in range(4):
    for i in range(3):
        for j in range(i,3):
            E = np.zeros((3,3)); E[i,j] = E[j,i] = 1.
            sbasis.append(np.kron(E, np.outer(H[s],H[s])))
sbasis = np.stack(sbasis)
As = np.einsum("ni,kij,nj->nk", K,sbasis,K)
Cs = {}
for name, weight in [
    ("absolute", np.ones(96)),
    ("relative", 1/np.maximum(v,0.03)),
    ("intermediate", 1/np.sqrt(np.maximum(v,0.03))),
]:
    co = np.linalg.lstsq(As*weight[:,None],v*weight,rcond=None)[0]
    C = np.einsum("k,kij->ij",co,sbasis)
    Cs[name] = C
    print("\nStructured",name,"absolute/relative RMS:",
          np.sqrt(np.mean((As@co-v)**2)),np.sqrt(np.mean(((As@co-v)/v)**2)))
    print("Mode colour covariance matrices and eigenvalues:")
    for s in range(4):
        P = np.kron(np.eye(3),H[s:s+1])
        S = P@C@P.T
        print(s, np.round(S,6), "eig", np.round(np.linalg.eigvalsh(S),7))
np.savez("/work/moment_analysis.npz",mu_full=mu_full,mu_rgb=mu_rgb,
         Cfull=Cfull,H=H,**Cs)
