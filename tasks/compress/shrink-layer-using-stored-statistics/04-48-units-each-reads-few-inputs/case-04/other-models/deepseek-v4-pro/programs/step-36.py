# WHY: Compute base_rho_off and delta_rho_off arrays for fast evaluation of rho(beta).
import numpy as np
from scipy.stats import norm, multivariate_normal
import time

data = np.load('/work/precomp.npz')
C0_off = data['C0_off']
Ck_off = data['Ck_off']  # (57, 1128)
Sgn = data['Sgn']
iu = data['iu']
iu0 = iu[0]
iu1 = iu[1]
Sgn_off = Sgn[iu0, iu1]

base_rho = Sgn_off * C0_off  # (1128,)
delta_rho = Sgn_off[None, :] * Ck_off  # (57, 1128)

# Save these for optimization
np.savez('/work/opt_data.npz',
         base_rho=base_rho,
         delta_rho=delta_rho,
         a_i=data['a_i'],
         a_k=data['a_k'],
         sigma_i=data['sigma_i'],
         sigma_k=data['sigma_k'],
         mu_i_marg=data['mu_i_marg'],
         mu_k_marg=data['mu_k_marg'],
         var_h_marg=data['var_h_marg'],
         W2=data['W2'],
         v2=data['v2'],
         iu0=iu0,
         iu1=iu1,
         p=48, q=96)
print("Saved optimization data.")
