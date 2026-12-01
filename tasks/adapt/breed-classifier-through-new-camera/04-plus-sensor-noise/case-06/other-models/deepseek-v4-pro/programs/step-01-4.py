# WHY: Inspect the camera parameters and source network statistics to understand the transformation.
import numpy as np

# W is preloaded
print("cam_mix:", W['cam_mix'])
print("cam_gain:", W['cam_gain'])
print("cam_gamma:", W['cam_gamma'])
print("cam_blur:", W['cam_blur'])
print("cam_noise:", W['cam_noise'])
# Also check some source weights shapes and stats
print("conv1_w shape:", W['conv1_w'].shape)
print("conv1_w min max:", W['conv1_w'].min(), W['conv1_w'].max())
print("conv1_b shape:", W['conv1_b'].shape)
# Print attention query
print("attn_q:", W['attn_q'][:10], "...")
