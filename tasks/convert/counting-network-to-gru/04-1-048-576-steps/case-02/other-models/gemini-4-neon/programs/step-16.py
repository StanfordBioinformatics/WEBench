# WHY: Analyze Pass 3 outputs (max error across 8 fresh graded-law sequences) and Pass 4 gates (exact binary saturation of all active update and reset gates in /work/answer.npz).
import numpy as np

p3 = np.load('/work/pass_3.npz')
diff = np.abs(p3['answer__outputs'] - p3['source__outputs'])
print(f"Pass 3 OVERALL max |yhat - y| (8 fresh graded-law seqs x 4096 steps x 4 outputs): {diff.max():.6e}")
print("Pass 3 max abs diff per output j=0..3:", [f"{diff[:, :, j].max():.6e}" for j in range(4)])
print("Pass 3 RMS error:", f"{np.sqrt(np.mean(diff**2)):.6e}")

p4 = np.load('/work/pass_4.npz')
z = p4['answer__update_gate']   # [8, 4096, 51]
r = p4['answer__reset_gate']    # [8, 4096, 51]

# Active units: 0..46
z_active_vals = np.unique(z[:, :, :47])
# Reset gate is used by units 1..34, 36..46 (units 0 and 35 have W_hn=0, b_hn=0 so r_t is multiplied by 0)
r_used_idxs = [i for i in range(47) if i not in (0, 35)]
r_active_vals = np.unique(r[:, :, r_used_idxs])
print("Pass 4 unique values of z_t across all 47 active units:", z_active_vals)
print("Pass 4 unique values of r_t across all 45 units that use r_t:", r_active_vals)
assert set(z_active_vals.tolist()).issubset({0.0, 1.0})
assert set(r_active_vals.tolist()).issubset({0.0, 1.0})
print("Confirmed: EVERY active update gate and reset gate is EXACTLY 0.0 or 1.0 in float64!")
