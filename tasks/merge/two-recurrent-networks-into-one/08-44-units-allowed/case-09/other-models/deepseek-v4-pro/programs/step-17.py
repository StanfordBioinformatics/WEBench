# WHY: Compute SVD of A_W_hh and B_W_hh to see overall rank.
import numpy as np
A_W_hh = W['A_W_hh']
B_W_hh = W['B_W_hh']
Ua, sa, Vta = np.linalg.svd(A_W_hh, full_matrices=False)
Ub, sb, Vtb = np.linalg.svd(B_W_hh, full_matrices=False)
print("A W_hh singular values (top 30):", sa[:30])
print("B W_hh singular values (top 30):", sb[:30])
cum_a = np.cumsum(sa**2)/np.sum(sa**2)
cum_b = np.cumsum(sb**2)/np.sum(sb**2)
for th in [0.9, 0.95, 0.99, 0.999]:
    print(f"A rank for {th}: {np.searchsorted(cum_a, th)+1}")
    print(f"B rank for {th}: {np.searchsorted(cum_b, th)+1}")
