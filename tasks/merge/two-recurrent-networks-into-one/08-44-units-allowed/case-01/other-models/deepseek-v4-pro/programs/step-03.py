# WHY: Analyze the source networks to understand their structure and identify potentially removable units.
import numpy as np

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

def analyze_source(name, W_ih, W_hh, b_ih, b_hh, V, c):
    H = 64
    # norms of columns of W_hh (influence of each hidden unit on next state)
    col_norms_hh = np.linalg.norm(W_hh, axis=0)  # shape (64,)
    # norms of rows of W_hh (influence of each gate on state)
    row_norms_hh = np.linalg.norm(W_hh, axis=1)  # shape (192,)
    # norms of rows of V (output contribution of each unit)
    col_norms_V = np.linalg.norm(V, axis=0)  # shape (64,)
    # norms of rows of W_ih (input to each gate)
    row_norms_ih = np.linalg.norm(W_ih, axis=1)  # shape (192,)
    # biases
    b_r = b_ih[:64]
    b_z = b_ih[64:128]
    b_n = b_ih[128:192]
    b_hr = b_hh[:64]
    b_hz = b_hh[64:128]
    b_hn = b_hh[128:192]
    
    print(f"\n=== {name} ===")
    print("Column norms of W_hh (input from h_{t-1}):")
    print("  min, max, mean:", col_norms_hh.min(), col_norms_hh.max(), col_norms_hh.mean())
    print("  sorted smallest 10:", np.sort(col_norms_hh)[:10])
    print("Column norms of V (output weight per unit):")
    print("  min, max, mean:", col_norms_V.min(), col_norms_V.max(), col_norms_V.mean())
    print("  sorted smallest 10:", np.sort(col_norms_V)[:10])
    print("Biases: r gate: min", b_r.min(), "max", b_r.max(), "mean", b_r.mean())
    print("  z gate: min", b_z.min(), "max", b_z.max(), "mean", b_z.mean())
    print("  n gate: min", b_n.min(), "max", b_n.max(), "mean", b_n.mean())
    print("Hidden biases: hr min", b_hr.min(), "max", b_hr.max(), "mean", b_hr.mean())
    print("  hz min", b_hz.min(), "max", b_hz.max(), "mean", b_hz.mean())
    print("  hn min", b_hn.min(), "max", b_hn.max(), "mean", b_hn.mean())
    
    # Check if any columns of W_hh are all zero
    zero_cols = np.where(col_norms_hh == 0)[0]
    print("Zero columns in W_hh:", zero_cols)
    # Check if any rows of V are all zero
    zero_rows_V = np.where(np.linalg.norm(V, axis=1) == 0)[0]
    print("Zero rows in V:", zero_rows_V)
    
    # Check correlation between A and B weights? Do later.

analyze_source("A", A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c)
analyze_source("B", B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c)

# Compare A and B: compute normalized difference
print("\n=== Comparison ===")
print("Frobenius norm of A_W_hh - B_W_hh:", np.linalg.norm(A_W_hh - B_W_hh))
print("Frobenius norm of A_W_ih - B_W_ih:", np.linalg.norm(A_W_ih - B_W_ih))
print("Frobenius norm of A_V - B_V:", np.linalg.norm(A_V - B_V))
# Correlation between A and B hidden states? Can't do without data.
# But we can check if the weight matrices have similar row space.
Ua, sa, Vta = np.linalg.svd(A_W_hh, full_matrices=False)
Ub, sb, Vtb = np.linalg.svd(B_W_hh, full_matrices=False)
# Compare singular vectors
print("First 5 singular values A:", sa[:5])
print("First 5 singular values B:", sb[:5])
# Check if the principal subspaces align
# Compute principal angles between the row spaces? Or between the weight matrices directly.
# Let's compute the projection of B's weights onto A's weight subspace.
# Actually, we can check how much of B_W_hh can be explained by A_W_hh via linear regression.
# That is: find X such that A_W_hh @ X ≈ B_W_hh. The residual norm gives a measure.
# Since A_W_hh is 192x64, we can do least squares: X = pinv(A_W_hh) @ B_W_hh.
X = np.linalg.lstsq(A_W_hh, B_W_hh, rcond=None)[0]
B_approx = A_W_hh @ X
print("Norm of B_W_hh - A_W_hh @ X:", np.linalg.norm(B_W_hh - B_approx))
print("Relative error:", np.linalg.norm(B_W_hh - B_approx) / np.linalg.norm(B_W_hh))
# Similarly for W_ih
X_ih = np.linalg.lstsq(A_W_ih, B_W_ih, rcond=None)[0]
B_ih_approx = A_W_ih @ X_ih
print("Norm of B_W_ih - A_W_ih @ X_ih:", np.linalg.norm(B_W_ih - B_ih_approx))
print("Relative error:", np.linalg.norm(B_W_ih - B_ih_approx) / np.linalg.norm(B_W_ih))
# This suggests whether B's weights lie in the span of A's weights. If the relative error is small, they share a common basis.
