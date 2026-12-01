# WHY: Generate 200 random images for prototype search.
import numpy as np
np.random.seed(123)
n = 200
# Random standardized pixels uniform in [-2, 2]
x = np.random.uniform(-2, 2, (n, 3, 64, 64)).astype(np.float64)
np.save('/work/random200.npy', x)
print("Generated 200 random images, shape:", x.shape)
