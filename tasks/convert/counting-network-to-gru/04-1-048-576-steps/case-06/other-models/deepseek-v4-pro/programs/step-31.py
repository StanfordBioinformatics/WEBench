# WHY: Generate a random sequence of length 4096 for testing
import numpy as np
T = 4096
np.random.seed(42)
x0 = np.random.choice([-1.0, 1.0], size=(1, T, 1))
x1 = np.random.choice([-1.0, 1.0], size=(1, T, 1))
x2 = np.random.uniform(-1, 1, size=(1, T, 1))
x = np.concatenate([x0, x1, x2], axis=-1)
np.save('/work/rand4096.npy', x)
print("Saved rand4096.npy")
