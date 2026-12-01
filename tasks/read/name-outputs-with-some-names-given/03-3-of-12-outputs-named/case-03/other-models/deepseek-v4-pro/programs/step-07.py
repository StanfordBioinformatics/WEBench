# WHY: Generate some simple test inputs to run through the network via EXECUTE.
import numpy as np

# Input shape: (3, 64, 64) flattened C,H,W
# Create a few inputs:
inputs = []
# 1. All zeros (mid-gray)
inputs.append(np.zeros(3*64*64, dtype=np.float64))
# 2. All ones (slightly bright? x=1 -> pixel = 0.75*255 = 191)
inputs.append(np.ones(3*64*64, dtype=np.float64))
# 3. Random uniform in [-1,1]
np.random.seed(0)
inputs.append(np.random.uniform(-1, 1, 3*64*64).astype(np.float64))
# 4. Channel 1 (R) = 1, others 0
x = np.zeros(3*64*64, dtype=np.float64)
x[0*64*64:1*64*64] = 1.0
inputs.append(x)
# 5. Channel 2 (G) = 1
x = np.zeros(3*64*64, dtype=np.float64)
x[1*64*64:2*64*64] = 1.0
inputs.append(x)
# 6. Channel 3 (B) = 1
x = np.zeros(3*64*64, dtype=np.float64)
x[2*64*64:3*64*64] = 1.0
inputs.append(x)

inputs = np.array(inputs)  # (6, 12288)
np.save('/work/test_inputs.npy', inputs)
print("Saved 6 test inputs to /work/test_inputs.npy, shape:", inputs.shape)
