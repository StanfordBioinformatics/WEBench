# WHY: Generate a random test sequence of length 20
import numpy as np
T = 20
np.random.seed(0)
x0 = np.random.choice([-1.0, 1.0], size=(1, T, 1))
x1 = np.random.choice([-1.0, 1.0], size=(1, T, 1))
x2 = np.random.uniform(-1, 1, size=(1, T, 1))
x = np.concatenate([x0, x1, x2], axis=-1)
np.save('/work/rand20.npy', x)
print(x)
