# WHY: Inspect state around unit32 wrap in pass_4
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]  # [4096, 48]
inputs = np.load('/work/inputs_4096.npy')[0]  # [4096, 3]

# Find first wrap of unit32
unit32 = state[:, 32]
d32 = np.diff(unit32)
wrap_idx = np.where(d32 < 0)[0]
print("First wrap at:", wrap_idx[0])
idx = wrap_idx[0]

# Print units around that time
units_to_show = [1, 12, 16, 29, 32, 35, 39, 46, 30]
for t in range(max(0, idx-3), min(4096, idx+5)):
    print(f"t={t}: ", end="")
    for u in units_to_show:
        print(f"u{u}:{state[t,u]:.4f} ", end="")
    print(f"x={inputs[t]}")
