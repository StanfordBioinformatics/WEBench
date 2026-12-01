# WHY: Generate 16 random input images in the standardized pixel space (uniform in [-2,2])
# to test our candidate layer's agreement with the source network's predictions.
import numpy as np

np.random.seed(0)
inputs = np.random.uniform(-2, 2, size=(16, 3, 64, 64)).astype(np.float64)
# Flatten each to 12288? The execute block expects inputs as list of arrays? The spec says:
# "inputs": [[...], ...] or "/work/<inputs>.npy" or {"set": "<name>", "index": [i, ...]}
# So we can provide a list of arrays. But for file, it should be a .npy containing a single array?
# The documentation: "/work/<inputs>.npy" - likely a .npy file with shape (N, 12288) or (N, 3,64,64)?
# Let's check the execute doc: "One input is one [3,64,64] input." So the file should be an array of shape (N, 3, 64, 64) probably. We'll save as .npy.
np.save('/work/random_inputs.npy', inputs)
print("Saved 16 random inputs to /work/random_inputs.npy")
print("Shape:", inputs.shape)
