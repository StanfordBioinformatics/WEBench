# WHY: Analyze conv1 filters to see color biases that might correspond to breed coat colors.
import numpy as np

conv1_w = W['conv1_w']  # (32, 3, 3, 5)
print("conv1_w shape:", conv1_w.shape)
# Compute the sum of weights over spatial dimensions for each output channel and input channel
# shape: (32, 3)
spatial_sum = np.sum(conv1_w, axis=(2,3))  # sum over H,W
print("Spatial sum of conv1 filters (32x3):")
print(spatial_sum)
# Also look at biases
conv1_b = W['conv1_b']
print("conv1_b:", conv1_b)
