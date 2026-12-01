# WHY: Generate a short test sequence and save for EXECUTE testing
import numpy as np

T = 100
# Sequence that cycles through sign combos and has some x2 values
x01 = np.array([[1,1], [1,-1], [-1,1], [-1,-1]] * (T//4 + 1))[:T]
x2 = np.zeros((T, 1))
# Add some pulses
x2[2, 0] = 0.75
x2[5, 0] = -0.5
x2[10, 0] = 0.25
x2[15, 0] = -0.75
x2[20, 0] = 0.125
inputs = np.concatenate([x01, x2], axis=1).astype(np.float64)
# Add batch dim
inputs = inputs[np.newaxis, :, :]  # [1, 100, 3]
print("Test inputs shape:", inputs.shape)
print(inputs[0, :10])
np.save('/work/test_input.npy', inputs)
