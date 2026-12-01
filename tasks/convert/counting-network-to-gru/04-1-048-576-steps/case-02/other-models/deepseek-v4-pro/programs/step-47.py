# WHY: Identify which source units can be merged or eliminated by analyzing states
import numpy as np

data = np.load('/work/pass_6.npz', allow_pickle=True)
states = data['source__state'][0]  # (4096, 52)

# Check for units that are always zero or constant
for i in range(52):
    unique_vals = np.unique(states[:, i])
    if len(unique_vals) <= 2:
        print(f"Unit {i:2d}: unique values = {unique_vals}")

# Check for units that are linear combinations of others (with tolerance)
# Compute correlation matrix on non-zero columns only
active = np.any(states != 0, axis=0)
active_states = states[:, active]
print("\nActive units:", np.where(active)[0])

# For each active unit, check if it's a scaled version of another
n_active = np.sum(active)
corr = np.corrcoef(active_states.T)
print("Highly correlated pairs (|corr| > 0.9999):")
for i in range(n_active):
    for j in range(i+1, n_active):
        if np.abs(corr[i, j]) > 0.9999:
            ui = np.where(active)[0][i]
            uj = np.where(active)[0][j]
            # Check ratio
            mask = states[:, ui] != 0
            if np.any(mask):
                ratio = states[mask, uj] / states[mask, ui]
                print(f"  Units {ui:2d} and {uj:2d}: corr={corr[i,j]:.6f}, ratio mean={np.mean(ratio):.4f}, std={np.std(ratio):.6f}")
