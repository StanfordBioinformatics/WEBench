# WHY: Generate 16 random inputs with independent N(0,1) pixel values and save for EXECUTE.
import numpy as np

np.random.seed(10)
# Standardized pixel space: independent N(0,1)
x = np.random.randn(16, 3, 64, 64).astype(np.float64)
np.save('/work/inputs_16_normal.npy', x)
print("Saved 16 N(0,1) inputs")
print("Stats: min, max, mean, std")
print(x.min(), x.max(), x.mean(), x.std())
