# WHY: Generate a longer sequence (1024 steps) and run source to observe counter unit 32 and outputs
import numpy as np

np.random.seed(123)
T = 1024
k = 1
x01 = np.random.choice([-1, 1], size=(k, T, 2))
vals = (2 * np.arange(128) - 127) / 128.0
x2 = np.random.choice(vals, size=(k, T, 1))
inputs = np.concatenate([x01, x2], axis=2).astype(np.float64)
np.save('/work/inputs_1024.npy', inputs)
