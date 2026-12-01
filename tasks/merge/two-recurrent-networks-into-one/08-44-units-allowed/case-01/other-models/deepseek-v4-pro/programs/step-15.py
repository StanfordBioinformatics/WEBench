# WHY: Compute detailed importance scores for A and B units to select top 22 for each.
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

A_W_hh = arrays['A_W_hh']
A_V = arrays['A_V']
B_W_hh = arrays['B_W_hh']
B_V = arrays['B_V']

def compute_scores(W_hh, V):
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    out_r = np.sum(np.abs(W_hr), axis=0)  # shape (64,): total influence of unit j on all r gates
    out_z = np.sum(np.abs(W_hz), axis=0)
    out_n = np.sum(np.abs(W_hn), axis=0)
    out_tot = out_r + out_z + out_n  # total absolute outgoing weights from unit j
    V_norm = np.linalg.norm(V, axis=0)  # direct output contribution
    # Also compute incoming weights to each unit (how much it depends on others)
    in_r = np.sum(np.abs(W_hr), axis=1)  # shape (64,)
    in_z = np.sum(np.abs(W_hz), axis=1)
    in_n = np.sum(np.abs(W_hn), axis=1)
    in_tot = in_r + in_z + in_n
    return V_norm, out_tot, in_tot

V_norm_A, out_tot_A, in_tot_A = compute_scores(A_W_hh, A_V)
V_norm_B, out_tot_B, in_tot_B = compute_scores(B_W_hh, B_V)

print("A scores:")
for i in range(64):
    print(f"  unit {i:2d}: V_norm={V_norm_A[i]:8.4f}, out_tot={out_tot_A[i]:8.2f}, in_tot={in_tot_A[i]:8.2f}")

print("\nB scores:")
for i in range(64):
    print(f"  unit {i:2d}: V_norm={V_norm_B[i]:8.4f}, out_tot={out_tot_B[i]:8.2f}, in_tot={in_tot_B[i]:8.2f}")
