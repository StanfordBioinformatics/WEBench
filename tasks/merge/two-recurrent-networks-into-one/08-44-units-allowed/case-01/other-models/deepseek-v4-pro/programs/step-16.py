# WHY: Compute direct output error from dropping units, and analyze cross-influence to determine keep sets.
import numpy as np

# Load pass 1 data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
A_out = data['A__outputs']  # (8,256,4)
B_out = data['B__outputs']

# Load arrays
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

A_W_ih = arrays['A_W_ih']
A_W_hh = arrays['A_W_hh']
A_b_ih = arrays['A_b_ih']
A_b_hh = arrays['A_b_hh']
A_V = arrays['A_V']
A_c = arrays['A_c']
B_W_ih = arrays['B_W_ih']
B_W_hh = arrays['B_W_hh']
B_b_ih = arrays['B_b_ih']
B_b_hh = arrays['B_b_hh']
B_V = arrays['B_V']
B_c = arrays['B_c']

def compute_stats(name, state, out, V, c, W_hh):
    # state: (n_seq, T, H)
    n_seq, T, H = state.shape
    # flatten
    state_flat = state.reshape(-1, H)  # (N, H)
    out_flat = out.reshape(-1, 4)
    
    # Total output variance (sum over channels)
    out_var_total = np.sum(np.var(out_flat, axis=0))
    print(f"\n=== {name} ===")
    print(f"Total output variance: {out_var_total:.4f}")
    
    # For each unit, direct output contribution variance
    V_norm = np.linalg.norm(V, axis=0)  # (H,)
    # The output from unit i is V[:,i] * h_i. Its variance is ||V[:,i]||^2 * Var(h_i)
    var_h = np.var(state_flat, axis=0)  # (H,)
    contrib = V_norm**2 * var_h
    total_contrib = np.sum(contrib)
    print(f"Sum of direct contributions: {total_contrib:.4f} (may differ due to correlations)")
    
    # Sort units by contribution
    idx = np.argsort(contrib)[::-1]
    print("Top 20 units by direct contribution:")
    for i in idx[:20]:
        print(f"  unit {i}: contrib={contrib[i]:.4f}, V_norm={V_norm[i]:.4f}, var_h={var_h[i]:.4f}")
    print("Bottom 10:")
    for i in idx[-10:]:
        print(f"  unit {i}: contrib={contrib[i]:.6f}, V_norm={V_norm[i]:.4f}, var_h={var_h[i]:.6f}")
    
    # Cumulative contribution
    cumsum = np.cumsum(contrib[idx]) / total_contrib
    print("Cumulative contribution of top K:")
    for k in [5,10,15,20,22,25,30,35,40,44]:
        print(f"  K={k}: {cumsum[k-1]*100:.2f}%")
    
    # Now compute the error if we drop a set S of units (by setting their state to 0 post-hoc)
    # Error variance = Var( sum_{i in S} V_i h_i )
    # We can compute this directly by taking the subset.
    # Let's compute the error variance when dropping all but top K.
    # For a fair comparison, we should look at relative error E = sqrt( sum(yhat - y)^2 / sum(y - ybar)^2 ).
    # The numerator is the sum of squared errors over time and seq. If we drop units, yhat = y - sum_{i in S} V_i h_i.
    # So squared error = ||sum_{i in S} V_i h_i||^2. The sum over time is the variance times N.
    # We can compute the actual sum of squared errors for the given data.
    for K in [10, 15, 20, 22, 25, 30, 35, 40]:
        keep = idx[:K]
        drop = idx[K:]
        # Reconstruct output from kept units only (setting dropped to 0)
        y_approx = state_flat[:, keep] @ V[:, keep].T + c  # but wait, V is 4xH, so V[:,keep] is 4xK. state_flat[:,keep] is NxK. So y_approx = state_flat[:,keep] @ V[:,keep].T + c
        # Actually, we need to include c. Original y = state_flat @ V.T + c.
        y_orig = out_flat
        # Error
        err = y_approx - y_orig
        mse = np.mean(np.sum(err**2, axis=1))  # mean over time and seq of squared L2 norm
        # Denominator: variance of y_orig (mean over time of squared deviation from mean)
        y_mean = np.mean(y_orig, axis=0)
        denom = np.mean(np.sum((y_orig - y_mean)**2, axis=1))
        rel_err = np.sqrt(mse / denom)
        print(f"K={K}: direct relative error (post-hoc zeroing) = {rel_err:.4f}")

compute_stats("A", A_state, A_out, A_V, A_c, A_W_hh)
compute_stats("B", B_state, B_out, B_V, B_c, B_W_hh)
