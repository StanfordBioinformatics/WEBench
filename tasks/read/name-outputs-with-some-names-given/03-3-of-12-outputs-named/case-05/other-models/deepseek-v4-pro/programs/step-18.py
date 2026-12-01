# WHY: Generate diverse random inputs to probe unit responses.
import numpy as np

num_inputs = 256
np.random.seed(123)
inputs = np.random.randn(num_inputs, 3, 64, 64).astype(np.float64).reshape(num_inputs, -1)
# Clip to reasonable range
inputs = np.clip(inputs, -3, 3)
np.save('/work/random_inputs.npy', inputs)
print(f"Generated {num_inputs} random inputs, shape {inputs.shape}")
