# WHY: generate more test inputs to understand the network's bias
import numpy as np

# extreme inputs
inputs = []
for val in [-2, -1, 0, 1, 2]:
    inputs.append(np.full((1, 3, 64, 64), val, dtype=np.float64))
# random uniform [-2,2]
np.random.seed(123)
inputs.append(np.random.uniform(-2, 2, (1, 3, 64, 64)).astype(np.float64))
# random normal std 2
inputs.append(np.random.randn(1, 3, 64, 64).astype(np.float64) * 2)
inputs = np.concatenate(inputs, axis=0)
np.save('/work/test_inputs2.npy', inputs)
print(f"Generated {len(inputs)} inputs")
