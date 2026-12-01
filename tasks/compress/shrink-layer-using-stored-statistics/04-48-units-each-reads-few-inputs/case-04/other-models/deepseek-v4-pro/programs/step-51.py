# WHY: Check if Sigma from beta_best is PSD and compute its v2 residual and tail sum.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import sqrtm
import time

# Load data
data = np.load('/work/opt_data.npz')
base_rho = data['base_rho']
delta_rho = data['delta_rho']
a_i = data['a_i']
a_k = data['a_k']
sigma_i = data['sigma_i']
sigma_k = data['sigma_k']
mu_i_marg = data['mu_i_marg']
mu_k_marg = data['mu_k_marg']
var_h_marg = data['var_h_marg']
W2 = data['W2']
v2 = data['v2']
iu0 = data['iu0']
iu1 = data['iu1']
q = data['q'].item()
num_beta = delta_rho.shape[0]

# Load precomp data for Sigma0 and N_mat
precomp = np.load('/work/precomp.npz')
Sigma0 = precomp['Sigma0']
N_mat = precomp['N_mat']  # (78, 57) actually saved as (57, 12, 12)? No, it's (78, 57) in the saved file? Let's check.
print("N_mat shape:", N_mat.shape)
# Actually, in precomp.npz, N_mat was saved as (78, 57) because it's the nullspace of A (78 x 57). Wait, earlier we built N_mat as list of 12x12 matrices, then saved as array. Let's load and check.
