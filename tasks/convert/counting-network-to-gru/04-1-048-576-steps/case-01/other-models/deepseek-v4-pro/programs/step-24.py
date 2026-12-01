# WHY: Generate a 4096-step random sequence and run source to check max of unit 32
import numpy as np

np.random.seed(999)
T = 4096
k = 1
x01 = np.random.choice([-1, 1], size=(k, T, 2))
vals = (2 * np.arange(128) - 127) / 128.0
x2 = np.random.choice(vals, size=(k, T, 1))
inputs = np.concatenate([x01, x2], axis=2).astype(np.float64)
np.save('/work/inputs_4096.npy', inputs)
