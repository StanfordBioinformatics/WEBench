# WHY: Check time series of key counter units in pass 6
import numpy as np

data = np.load('/work/pass_6.npz', allow_pickle=True)
states = data['source__state'][0]  # (4096, 52)
outputs = data['source__outputs'][0]

# Print unit 27, 33, 12, 21 for first 100 steps
print("Step\tUnit27\tUnit33\tUnit12\tUnit21\tUnit39\tUnit51")
for t in range(0, 100, 1):
    print(f"{t:4d}\t{states[t,27]:.4f}\t{states[t,33]:.4f}\t{states[t,12]:.4f}\t{states[t,21]:.4f}\t{states[t,39]:.4f}\t{states[t,51]:.4f}")

# Also print at steps 1000, 2000, 3000, 4000
for t in [1000, 2000, 3000, 4095]:
    print(f"{t:4d}\t{states[t,27]:.4f}\t{states[t,33]:.4f}\t{states[t,12]:.4f}\t{states[t,21]:.4f}\t{states[t,39]:.4f}\t{states[t,51]:.4f}")
