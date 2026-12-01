# WHY: Compute feasible delta range for each redirect pair under identity covariance (original weights) to simply adjust target bias, keeping target weights unchanged.
import numpy as np

fc2_w = W['fc2_w']  # (20,128)
fc2_b = W['fc2_b']  # (20,)
redirect = W['redirect'].astype(int)

n = 20
sources = redirect[:,0]
targets = redirect[:,1]
s2t = {s: t for s, t in redirect}

# Logit matrix L[k,j] = w_k^T w_j + b_k
L = fc2_w @ fc2_w.T + fc2_b[:, None]  # rows k, cols j

print("Feasible delta ranges for target bias increase (Sigma=I):")
for s, t in redirect:
    # M_s = max_{k != s,t} L[k, s]
    vals = [L[k, s] for k in range(n) if k != s and k != t]
    M_s = max(vals)
    best_k = np.argmax(vals)
    L_ts = L[t, s]
    required_delta_low = M_s - L_ts
    
    # min_{j != s,t} (L[j,j] - L[t,j])
    min_upper = np.inf
    worst_j = -1
    for j in range(n):
        if j == s or j == t:
            continue
        upper = L[j, j] - L[t, j]
        if upper < min_upper:
            min_upper = upper
            worst_j = j
    
    print(f"\n{s:2d} -> {t:2d}:")
    print(f"  L[t|s]={L_ts:.4f}, M_s={M_s:.4f} (best other={best_k})")
    print(f"  Required delta > {required_delta_low:.4f}")
    print(f"  Upper bound from class {worst_j}: {min_upper:.4f}")
    if required_delta_low < min_upper:
        delta = (required_delta_low + min_upper) / 2
        print(f"  Feasible! Suggested delta = {delta:.4f}")
    else:
        print(f"  NOT FEASIBLE. Gap = {required_delta_low - min_upper:.4f}")
