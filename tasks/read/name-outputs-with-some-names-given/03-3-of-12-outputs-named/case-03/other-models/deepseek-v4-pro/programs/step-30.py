# WHY: Generate 128 random inputs with small magnitude to fit a linear model of each unit's behavior.
import numpy as np

np.random.seed(42)
# Small random inputs: uniform in [-0.1, 0.1]
inputs = np.random.uniform(-0.1, 0.1, (128, 3*64*64)).astype(np.float64)
np.save('/work/small128.npy', inputs)
print("Generated 128 small inputs, shape:", inputs.shape)
