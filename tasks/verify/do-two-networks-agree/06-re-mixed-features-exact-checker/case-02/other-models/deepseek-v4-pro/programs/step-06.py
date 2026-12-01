# WHY: test random points to see if outputs differ significantly
import numpy as np

# Generate 5 random points in [-1,1]^16
np.random.seed(42)
inputs = np.random.uniform(-1, 1, (5, 16))
# Save to file
np.save('/work/inputs.npy', inputs)
print("inputs:\n", inputs)
