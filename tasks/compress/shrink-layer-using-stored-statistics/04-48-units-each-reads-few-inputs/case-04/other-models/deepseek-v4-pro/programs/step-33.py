# WHY: Debug the multivariate_normal.cdf error.
import numpy as np
from scipy.stats import multivariate_normal

# Load data
data = np.load('/work/precomp.npz')
iu = data['iu']
iu0 = iu[0]
iu1 = iu[1]
a_i = data['a_i']
a_k = data['a_k']
C0_off = data['C0_off']
Sgn = data['Sgn']
Sgn_off = Sgn[iu0, iu1]
rho_off = Sgn_off * C0_off

# Find indices where |rho| >= 0.9999
idx_list = np.where(np.abs(rho_off) >= 0.9999)[0]
print("Indices with |rho| >= 0.9999:", idx_list)
for idx in idx_list:
    a = a_i[idx]
    b = a_k[idx]
    rho = rho_off[idx]
    print(f"idx={idx}, a={a:.6f}, b={b:.6f}, rho={rho:.16f}")
    # Clip rho
    rho_clip = np.clip(rho, -1.0 + 1e-12, 1.0 - 1e-12)
    print(f"  rho_clip={rho_clip:.16f}")
    cov = np.array([[1, rho_clip], [rho_clip, 1]])
    eig = np.linalg.eigvalsh(cov)
    print(f"  eigenvalues: {eig}")
    try:
        p = multivariate_normal.cdf([a, b], mean=[0,0], cov=cov)
        print(f"  cdf success: {p:.10f}")
    except Exception as e:
        print(f"  cdf error: {e}")
        # Try with allow_singular
        try:
            p = multivariate_normal.cdf([a, b], mean=[0,0], cov=cov, allow_singular=True)
            print(f"  cdf with allow_singular: {p:.10f}")
        except Exception as e2:
            print(f"  still error: {e2}")
