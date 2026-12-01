# WHY: generate some test inputs for EXECUTE to observe the corrupted network's logit distribution
import numpy as np

# Zero input (mid-gray)
zero_input = np.zeros((1, 3, 64, 64), dtype=np.float64)
np.save('/work/zero_input.npy', zero_input)

# Random normal inputs (small std to stay in typical range? standardized pixels range ~[-2,2])
np.random.seed(42)
random_inputs = np.random.randn(16, 3, 64, 64).astype(np.float64) * 0.5  # std 0.5
np.save('/work/random_inputs.npy', random_inputs)

print("Generated zero_input and 16 random_inputs")
