# WHY: Generate 100 random images for baseline and candidate testing.
import numpy as np
np.random.seed(123)
n = 100
x = np.random.uniform(-2, 2, (n, 3, 64, 64)).astype(np.float64)
np.save('/work/random100.npy', x)
print("Saved 100 random images.")
