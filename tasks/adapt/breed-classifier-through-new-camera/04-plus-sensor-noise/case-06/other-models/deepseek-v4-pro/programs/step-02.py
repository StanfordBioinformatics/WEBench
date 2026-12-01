# WHY: Inspect camera parameters and source network statistics.
import numpy as np

print("cam_mix:", W['cam_mix'])
print("cam_gain:", W['cam_gain'])
print("cam_gamma:", W['cam_gamma'])
print("cam_blur:", W['cam_blur'])
print("cam_noise:", W['cam_noise'])
print("conv1_w shape:", W['conv1_w'].shape)
print("conv1_w min max:", W['conv1_w'].min(), W['conv1_w'].max())
print("conv1_b:", W['conv1_b'][:10])
print("attn_q[:10]:", W['attn_q'][:10])
