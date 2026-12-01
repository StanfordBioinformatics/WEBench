# WHY: Check max outputs and states from pass 6 (4096 random steps)
import numpy as np

data = np.load('/work/pass_6.npz', allow_pickle=True)
outputs = data['source__outputs']
states = data['source__state']
print("Outputs shape:", outputs.shape)
print("Max output per channel:", np.max(np.abs(outputs), axis=(0,1)))
print("Min output per channel:", np.min(outputs, axis=(0,1)))
print("Max state per unit:", np.max(np.abs(states), axis=(0,1)))
# Check if any output exceeds 1e6
print("Max abs output overall:", np.max(np.abs(outputs)))
