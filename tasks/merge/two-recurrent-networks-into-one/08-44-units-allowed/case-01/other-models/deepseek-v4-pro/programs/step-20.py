# WHY: Analyze the n-gate weight matrices to see if they are low-rank.
import numpy as np

arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass
if not arrays:
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

A_W_hn = arrays['A_W_hh'][128:192]  # 64x64
B_W_hn = arrays['B_W_hh'][128:192]

def analyze_n_gate(name, W_hn, W_in):
    print(f"\n=== {name} n-gate weights ===")
    U, s, Vt = np.linalg.svd(W_hn, full_matrices=False)
    print(f"W_hn singular values (top 20): {s[:20]}")
    print(f"W_hn effective rank (tol 1e-5): {np.sum(s > 1e-5)}")
    # Also check the combined matrix [W_hn, W_in]? 
    # But more importantly, the recurrent part.
    # Compute the nuclear norm and fraction of variance explained by top K
    cumsum = np.cumsum(s**2) / np.sum(s**2)
    for K in [5, 10, 15, 20, 22, 30, 40, 44]:
        print(f"  Top {K}: {cumsum[K-1]*100:.2f}%")
    
    U, s, Vt = np.linalg.svd(W_in, full_matrices=False)
    print(f"W_in singular values: {s}")

analyze_n_gate("A", A_W_hn, arrays['A_W_ih'][128:192])
analyze_n_gate("B", B_W_hn, arrays['B_W_ih'][128:192])
