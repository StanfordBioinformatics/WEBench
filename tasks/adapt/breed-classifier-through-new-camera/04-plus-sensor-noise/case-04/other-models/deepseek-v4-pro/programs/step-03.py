# WHY: Analyze source network's conv1 weights to understand spatial frequency content and potential robustness to blur.
import numpy as np

conv1_w = W['conv1_w']  # shape (32, 3, 3, 5)
conv1_b = W['conv1_b']
print("conv1_w shape:", conv1_w.shape)
print("conv1_b shape:", conv1_b.shape)

# Compute spatial frequency response of each kernel (average over output and input channels?)
# Let's look at the spatial profile.
# For each output channel and input channel, we have a 3x5 kernel. We can compute the sum over input channels to see the overall spatial weight.
spatial_weights = conv1_w.sum(axis=1)  # sum over input channels -> (32, 3, 5)
print("spatial_weights shape:", spatial_weights.shape)

# For each output channel, we can look at the spatial pattern.
# Let's compute the mean and std of the spatial weights.
print("Mean of spatial weights:", spatial_weights.mean())
print("Std of spatial weights:", spatial_weights.std())

# Check if kernels are low-pass or high-pass. We can look at the center vs surround.
# For a 3x5 kernel, the center is at (1,2) 0-indexed.
center_vals = spatial_weights[:, 1, 2]
surround_vals = spatial_weights.sum(axis=(1,2)) - center_vals
print("Center values mean:", center_vals.mean())
print("Surround sum mean:", surrround_vals.mean())
