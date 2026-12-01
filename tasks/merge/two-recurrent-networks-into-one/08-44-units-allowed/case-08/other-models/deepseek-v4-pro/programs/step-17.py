# WHY: Analyze singular values of each gate's W_hh to determine compressibility
import numpy as np

src = np.load('/work/_public.npz')
A_W_hh = src['A_W_hh']
B_W_hh = src['B_W_hh']

for name, W_hh in [('A', A_W_hh), ('B', B_W_hh)]:
    print(f"\n=== {name} ===")
    for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
        W = W_hh[idx]
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        print(f"Gate {gate}: singular values (top 25): {s[:25]}")
        # cumulative sum of squares
        var = s**2
        cumsum = np.cumsum(var) / np.sum(var)
        # find K for 99%, 99.9%, 99.99%
        for thresh in [0.99, 0.999, 0.9999]:
            k = np.searchsorted(cumsum, thresh) + 1
            print(f"  {thresh*100:.1f}% energy at K={k}")
        # Also check the condition number
        print(f"  s[0]={s[0]:.4f}, s[-1]={s[-1]:.6f}, effective rank (s>1e-6)={np.sum(s>1e-6)}")
