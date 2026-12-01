# WHY: Create a proper candidate with linear approximation of inverse camera.
# Use W from environment; it is a dict with all source arrays.
import numpy as np

# Verify W keys
print("W keys:", list(W.keys()))

# Extract camera params
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

# Linear approximation of inverse gamma: around x_y=0, inverse is scaling by 1/gamma.
# Also invert color mix and gain.
# The full linear inverse from x_y to x_p: x_p = blur^{-1} ( (1/g) M^{-1} diag(1/gamma) ) x_y
# But we don't invert blur yet; we just do color and gamma.
# T = (1/g) * inv(M) @ diag(1/gamma)  (3x3 matrix)
M_inv = np.linalg.inv(cam_mix)
T = (1.0 / cam_gain) * M_inv @ np.diag(1.0 / cam_gamma)
print("T:\n", T)

# Now modify conv1_w: new_w[o, i, h, w] = sum_j old_w[o, j, h, w] * T[j, i]
conv1_w_old = W['conv1_w']  # (32, 3, 3, 5)
conv1_w_new = np.einsum('ojhw, ji -> oihw', conv1_w_old, T)
print("conv1_w_new shape:", conv1_w_new.shape)
print("conv1_w_new min/max:", conv1_w_new.min(), conv1_w_new.max())

# Bias unchanged? Let's keep bias as is for now.
conv1_b_new = W['conv1_b'].copy()

# Build new weights dict (all other weights unchanged)
new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        new_weights[name] = conv1_w_new.astype(np.float64)
    elif name == 'conv1_b':
        new_weights[name] = conv1_b_new.astype(np.float64)
    else:
        new_weights[name] = arr.astype(np.float64)

# Save candidate
np.savez('/work/answer_linear.npz', **new_weights)
print("Saved linear candidate.")
