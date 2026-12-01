# WHY: Load the state data from pass 1 and analyze per-unit statistics (mean, std) to see if some units are nearly constant.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8, 256, 64)
B_state = data['B__state']

# Compute mean and std over time and sequences for each unit
A_mean = np.mean(A_state, axis=(0,1))  # (64,)
A_std = np.std(A_state, axis=(0,1))    # (64,)
B_mean = np.mean(B_state, axis=(0,1))
B_std = np.std(B_state, axis=(0,1))

print("A per-unit mean range:", A_mean.min(), A_mean.max())
print("A per-unit std range:", A_std.min(), A_std.max())
print("A units with std < 0.01:", np.where(A_std < 0.01)[0])
print("A units with std < 0.001:", np.where(A_std < 0.001)[0])

print("\nB per-unit mean range:", B_mean.min(), B_mean.max())
print("B per-unit std range:", B_std.min(), B_std.max())
print("B units with std < 0.01:", np.where(B_std < 0.01)[0])

# Also check correlation between V column norm and state std
from arrays import A_V, B_V
col_norms_A = np.linalg.norm(A_V, axis=0)
col_norms_B = np.linalg.norm(B_V, axis=0)

# Plot? Can't, but print sorted together
print("\nA: V col norm vs state std (sorted by V norm):")
idx = np.argsort(col_norms_A)
for i in idx:
    print(f"  unit {i}: V_norm={col_norms_A[i]:.4f}, state_mean={A_mean[i]:.4f}, state_std={A_std[i]:.4f}")

# For A, let's also compute the norm of incoming weights from all units (rows of W_hh)
from arrays import A_W_hh
in_norms_A = np.linalg.norm(A_W_hh, axis=1)  # for each gate row? Actually W_hh is (192,64). Each row corresponds to a gate for a unit. We need per-unit incoming recurrent weight norm. 
# For unit i, the incoming weights to its r gate are W_hr[i,:], to z gate W_hz[i,:], to n gate W_hn[i,:].
# So we can sum the absolute values across the three gates for each unit.
W_hr = A_W_hh[:64]
W_hz = A_W_hh[64:128]
W_hn = A_W_hh[128:192]
# For each unit i, the total incoming recurrent influence from all units j is the sum over gates of |W_hr[i,j]| + |W_hz[i,j]| + |W_hn[i,j]|? Actually, the impact of unit j on unit i is through these weights. 
# The influence of dropping unit j on unit i's pre-activations is bounded by |W_hr[i,j]| + |W_hz[i,j]| + |W_hn[i,j]| (since h_j in [-1,1]).
# So the total vulnerability of unit i to dropped units is sum_{j not in S} (|W_hr[i,j]| + |W_hz[i,j]| + |W_hn[i,j]|).
# We can compute for each unit i the total incoming weight from all units: in_tot[i] = sum_j (|W_hr[i,j]| + |W_hz[i,j]| + |W_hn[i,j]|)
in_tot_A = np.sum(np.abs(W_hr), axis=1) + np.sum(np.abs(W_hz), axis=1) + np.sum(np.abs(W_hn), axis=1)
print("\nA total incoming recurrent weight per unit (influence from all units):")
print("min, max, mean:", in_tot_A.min(), in_tot_A.max(), in_tot_A.mean())

# Outgoing influence of unit j on all other units: out_tot[j] = sum_i (|W_hr[i,j]| + |W_hz[i,j]| + |W_hn[i,j]|)
out_tot_A = np.sum(np.abs(W_hr), axis=0) + np.sum(np.abs(W_hz), axis=0) + np.sum(np.abs(W_hn), axis=0)
print("A total outgoing recurrent weight per unit (influence on others):")
print("min, max, mean:", out_tot_A.min(), out_tot_A.max(), out_tot_A.mean())

# Let's sort units by a combined score: maybe V_norm * out_tot? Or just V_norm + out_tot?
score = col_norms_A + out_tot_A
print("\nA units sorted by score (V_norm + out_tot):")
idx = np.argsort(score)
for i in idx[-10:]:
    print(f"  unit {i}: score={score[i]:.4f}, V_norm={col_norms_A[i]:.4f}, out_tot={out_tot_A[i]:.4f}, state_std={A_std[i]:.4f}")
print("... and bottom 10:")
for i in idx[:10]:
    print(f"  unit {i}: score={score[i]:.4f}, V_norm={col_norms_A[i]:.4f}, out_tot={out_tot_A[i]:.4f}, state_std={A_std[i]:.4f}")
