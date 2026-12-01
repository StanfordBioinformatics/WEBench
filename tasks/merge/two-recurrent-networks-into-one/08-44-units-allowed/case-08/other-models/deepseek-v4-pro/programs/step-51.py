# WHY: Analyze effective rank of the stacked gate matrices for A and B to determine compressibility.
import numpy as np

src = np.load('/work/_public.npz')
for name in ['A', 'B']:
    W_hh = src[f'{name}_W_hh']  # (192, 64)
    H = 64
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    # Stack all gate matrices
    M = np.vstack([W_hr, W_hz, W_hn])  # (192, 64)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    print(f"{name}: Singular values of stacked W_hh (top 20): {s[:20]}")
    total_var = np.sum(s**2)
    cum_var = np.cumsum(s**2) / total_var
    for thresh in [0.9, 0.95, 0.99, 0.999]:
        k = np.searchsorted(cum_var, thresh) + 1
        print(f"  {thresh*100:.1f}% energy: K={k}")
    print(f"  Effective rank (s>1e-8): {np.sum(s>1e-8)}")
    
    # Also check V
    V = src[f'{name}_V']
    print(f"  V singular values: {np.linalg.svd(V, full_matrices=False)[1]}")
