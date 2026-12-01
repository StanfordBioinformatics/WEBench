# WHY: Compute linear approximation of inverse camera and modify conv1 weights accordingly.
import numpy as np

# Load source weights
src = dict(np.load('/work/source.npz', allow_pickle=True))  # Actually source is preloaded as W
# W is already in the namespace as a dict? In the sandbox, the weights are given as arrays in W.
# Let's use W from the environment.
# We'll compute T matrix.

cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

# A = (1/g) * inv(M)
M = cam_mix
g = cam_gain
M_inv = np.linalg.inv(M)
A = (1/g) * M_inv

# Linear approximation of inverse gamma: f(z) ≈ (1/gamma) * z
# So x_p ≈ A @ diag(1/gamma) @ x_y
# T = A @ diag(1/gamma)
gamma_inv = 1.0 / cam_gamma
T = A @ np.diag(gamma_inv)

print("T:\n", T)

# Now modify conv1_w
conv1_w_src = W['conv1_w']  # (32, 3, 3, 5)
conv1_b_src = W['conv1_b']  # (32,)

# For each output channel o, new weight for input channel i is sum_j old[o, j, :, :] * T[j, i]
conv1_w_new = np.tensordot(conv1_w_src, T, axes=([1], [1]))  # (32, 3, 3, 5) x (3,3) -> (32, 3, 3, 5)? Wait, we need to contract the input channel dimension of conv1_w_src (axis 1, size 3) with the first axis of T (size 3, corresponding to j). T has shape (3,3) where T[j,i] maps new input i to old input j. So we want: new[o, i, h, w] = sum_j old[o, j, h, w] * T[j, i].
# Using tensordot: axes=([1], [0]) because old's axis 1 is j, T's axis 0 is j.
conv1_w_new = np.tensordot(conv1_w_src, T, axes=([1], [0]))  # result shape: (32, 3, 5, 3, 3)? No, tensordot with axes=([1], [0]) will contract axis 1 of old with axis 0 of T. Old shape (32,3,3,5). T shape (3,3). After contraction, the remaining axes are: old (32, 3, 5) and T (3) -> but careful with order. Let's do explicit einsum.
conv1_w_new = np.einsum('ojhw, ji -> oihw', conv1_w_src, T)
print("conv1_w_new shape:", conv1_w_new.shape)
print("conv1_w_new min/max:", conv1_w_new.min(), conv1_w_new.max())

# Also we might need to adjust bias? The linear approximation doesn't account for the constant term in the inverse gamma (which is zero at z=0) or the mix offset (0.5). But the standardisation already includes the offset. Let's check: x_p = 4p - 2, x_y = 4y - 2. Our linear approximation was derived in standardized space. The offset should be zero because both are zero when p=0.5, y=0.5. So bias unchanged.
conv1_b_new = conv1_b_src.copy()

# Build new weights dict
new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        new_weights[name] = conv1_w_new
    elif name == 'conv1_b':
        new_weights[name] = conv1_b_new
    else:
        new_weights[name] = arr

# Save candidate
np.savez('/work/answer_linear.npz', **new_weights)
print("Saved linear approximation candidate.")
