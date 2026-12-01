# WHY: Compute Sigma for best beta and check PSD.
import numpy as np
from scipy.linalg import sqrtm

# Load precomp data
precomp = np.load('/work/precomp.npz')
Sigma0 = precomp['Sigma0']
N_mat = precomp['N_mat']  # (78, 57)
triu_idx = precomp['triu_idx']
n = 12

def vec_to_sym(v):
    S = np.zeros((n, n))
    S[triu_idx[0], triu_idx[1]] = v
    S = S + S.T - np.diag(np.diag(S))
    return S

# Load best beta
beta_data = np.load('/work/beta_best2.npz')
beta = beta_data['beta']
print("beta norm:", np.linalg.norm(beta))
delta = N_mat @ beta  # (78,)
Sigma = Sigma0 + vec_to_sym(delta)
eigvals = np.linalg.eigvalsh(Sigma)
print("Eigenvalues of Sigma:", eigvals)
print("Min eigenvalue:", np.min(eigvals))
print("Is PSD:", np.all(eigvals >= -1e-8))
