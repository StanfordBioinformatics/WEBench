# WHY: Inspect camera parameters and source network first layer to understand the transformation.
import numpy as np

print("cam_blur:", W['cam_blur'])
print("cam_mix:\n", W['cam_mix'])
print("cam_gain:", W['cam_gain'])
print("cam_gamma:", W['cam_gamma'])
print("cam_noise:", W['cam_noise'])

# Also check source conv1 shape and some stats
print("conv1_w shape:", W['conv1_w'].shape)
print("conv1_w min/max:", W['conv1_w'].min(), W['conv1_w'].max())
print("conv1_b min/max:", W['conv1_b'].min(), W['conv1_b'].max())

# Check if cam_mix is invertible
print("det cam_mix:", np.linalg.det(W['cam_mix']))
