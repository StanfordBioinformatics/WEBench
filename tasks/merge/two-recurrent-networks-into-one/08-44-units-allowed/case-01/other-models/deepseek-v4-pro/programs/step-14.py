# WHY: Analyze the non-zero row indices for A and B to understand which units are "active" (have input/recurrent weights for r and z gates).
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

A_W_ih = arrays['A_W_ih']
A_W_hh = arrays['A_W_hh']
B_W_ih = arrays['B_W_ih']
B_W_hh = arrays['B_W_hh']

def get_active_units(W_ih):
    # returns indices of units that have non-zero input weights in ALL three gates?
    # Actually, we want units that have ANY non-zero row in r gate or z gate or n gate?
    zero_rows_ih = np.where(np.all(W_ih == 0, axis=1))[0]
    # separate gates
    zero_r = zero_rows_ih[zero_rows_ih < 64]
    zero_z = zero_rows_ih[(zero_rows_ih >= 64) & (zero_rows_ih < 128)] - 64
    zero_n = zero_rows_ih[zero_rows_ih >= 128] - 128
    # units that have non-zero in all three?
    non_zero_r = np.setdiff1d(np.arange(64), zero_r)
    non_zero_z = np.setdiff1d(np.arange(64), zero_z)
    non_zero_n = np.setdiff1d(np.arange(64), zero_n)
    print(f"  Non-zero rows in r: {len(non_zero_r)} units: {non_zero_r}")
    print(f"  Non-zero rows in z: {len(non_zero_z)} units: {non_zero_z}")
    print(f"  Non-zero rows in n: {len(non_zero_n)} units: {non_zero_n}")
    # units that have non-zero in at least one gate?
    active_any = np.union1d(non_zero_r, np.union1d(non_zero_z, non_zero_n))
    print(f"  Active in any gate: {len(active_any)}")
    return non_zero_r, non_zero_z, non_zero_n

print("A:")
non_zero_r_A, non_zero_z_A, non_zero_n_A = get_active_units(A_W_ih)
print("\nB:")
non_zero_r_B, non_zero_z_B, non_zero_n_B = get_active_units(B_W_ih)

# Check overlap between A and B non-zero units
print("\nOverlap between A and B non-zero r units:", np.intersect1d(non_zero_r_A, non_zero_r_B))
print("Overlap between A and B non-zero z units:", np.intersect1d(non_zero_z_A, non_zero_z_B))
# n units are all non-zero, so all 64 overlap.

# Let's also compute the importance scores for pruning
A_V = arrays['A_V']
A_b_ih = arrays['A_b_ih']
A_b_hh = arrays['A_b_hh']
B_V = arrays['B_V']

# Importance score per unit: combine output weight norm and outgoing recurrent weight norm.
def compute_importance(W_hh, V):
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    # outgoing influence: column norms of absolute weights
    out_r = np.sum(np.abs(W_hr), axis=0)  # shape (64,)
    out_z = np.sum(np.abs(W_hz), axis=0)
    out_n = np.sum(np.abs(W_hn), axis=0)
    out_tot = out_r + out_z + out_n
    V_norm = np.linalg.norm(V, axis=0)  # shape (64,)
    # combined score (can weight)
    score = V_norm + 0.1 * out_tot  # adjust weight
    return score, V_norm, out_tot

score_A, V_norm_A, out_tot_A = compute_importance(A_W_hh, A_V)
score_B, V_norm_B, out_tot_B = compute_importance(B_W_hh, B_V)

print("\nA importance scores (top 22 and bottom 10):")
idx = np.argsort(score_A)
print("Bottom 10 units:", idx[:10], "scores:", score_A[idx[:10]])
print("Top 10 units:", idx[-10:][::-1], "scores:", score_A[idx[-10:][::-1]])

print("\nB importance scores (top 22 and bottom 10):")
idx = np.argsort(score_B)
print("Bottom 10 units:", idx[:10], "scores:", score_B[idx[:10]])
print("Top 10 units:", idx[-10:][::-1], "scores:", score_B[idx[-10:][::-1]])
