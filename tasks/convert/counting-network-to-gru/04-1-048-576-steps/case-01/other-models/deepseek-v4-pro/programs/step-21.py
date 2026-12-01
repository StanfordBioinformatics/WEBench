# WHY: Generate a test sequence to probe the automaton: cycle through 4 sign combos with x2=0
import numpy as np

T = 100
# Create a sequence that repeats the 4 combos every 4 steps, plus some constant x2
x01 = np.array([[1,1], [1,-1], [-1,1], [-1,-1]] * (T//4 + 1))[:T]
x2 = np.zeros((T, 1))
inputs = np.concatenate([x01, x2], axis=1).astype(np.float64)
print("Inputs shape:", inputs.shape)
print(inputs[:20])
np.save('/work/probe_signs.npy', inputs[np.newaxis, :, :])  # add batch dim
