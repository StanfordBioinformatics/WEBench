# WHY: Check active units in the 4096-step random sequence
import numpy as np

data = np.load('/work/pass_6.npz', allow_pickle=True)
states = data['source__state']
print("States shape:", states.shape)
# Find which units are ever non-zero across all 4096 steps
active = np.any(states[0] != 0, axis=0)
active_units = np.where(active)[0]
print("Number of active units:", len(active_units))
print("Active units:", sorted(active_units))
# Also find maximum absolute value for each unit
max_vals = np.max(np.abs(states[0]), axis=0)
for u in active_units:
    print(f"  Unit {u:2d}: max abs = {max_vals[u]:.6f}")
