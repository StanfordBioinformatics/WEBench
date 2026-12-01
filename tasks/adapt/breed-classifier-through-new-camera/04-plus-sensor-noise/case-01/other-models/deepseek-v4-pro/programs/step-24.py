# WHY: Compute the affine transformation that matches the mean and covariance of the camera output (under uniform original distribution) to the original standardized distribution.
# This uses only the camera parameters and an assumed input distribution (uniform in [0,1]), no network data.
import numpy as np

cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

# Assume original photo p has each pixel uniform in [0,1], independent across channels and pixels.
# Then x_p = 4p - 2 is uniform in [-2,2] per channel.
# Target statistics of x_p:
target_mean = np.zeros(3)
target_var = 4.0 / 3.0  # variance of uniform [-2,2]
target_cov = np.eye(3) * target_var

# Blur kernel statistics: blur is separable, sum of kernel = 1.
# For white noise input, the variance is multiplied by (sum h^2) for 1D.
h = cam_blur
ss_h = np.sum(h**2)
# Since blur is applied separably along height then width, the total variance factor is ss_h * ss_h
# Actually, applying 1D kernel along height then along width: if input is white noise with variance sigma^2,
# after height blur: each row is filtered, variance becomes sigma^2 * ss_h.
# Then width blur: each column is filtered, variance becomes (sigma^2 * ss_h) * ss_h = sigma^2 * ss_h^2.
# So total variance factor = ss_h**2.
ss = ss_h**2
print("Blur sum of squares factor:", ss)

# Variance of x_b (after blur) per channel:
var_xb = target_var * ss
print("var_xb:", var_xb)

# Now x_b is approximately Gaussian with mean 0 and cov diag(var_xb).
# Apply color mix and gain: x_v = g M x_b.
M = cam_mix
g = cam_gain
# Covariance of x_v:
cov_xv = (g**2) * M @ np.diag([var_xb]*3) @ M.T
print("cov_xv:\n", cov_xv)

# x_v is Gaussian with mean 0, cov cov_xv. Then clip to [-2,2] and apply gamma.
# We'll sample to estimate mean and covariance of x_y.
np.random.seed(999)
n_samples = 500000
# Sample from Gaussian x_v
L = np.linalg.cholesky(cov_xv)
# Generate standard normal
z = np.random.randn(n_samples, 3)
xv = z @ L.T  # (n, 3)

# Clip
xv_clipped = np.clip(xv, -2, 2)

# Apply gamma per channel
# x_y = 2 * ( (xv_clipped + 2)/2 )^gamma - 2
# For each channel, gamma is different.
# We'll compute per channel
xy = np.zeros_like(xv_clipped)
for c in range(3):
    base = (xv_clipped[:, c] + 2) / 2
    # base should be in [0,1] due to clipping, but ensure non-negative
    base = np.clip(base, 0, None)
    xy[:, c] = 2 * base ** cam_gamma[c] - 2

# Estimated mean and covariance of x_y
mu_y = np.mean(xy, axis=0)
cov_y = np.cov(xy, rowvar=False)
print("mu_y:", mu_y)
print("cov_y:\n", cov_y)

# We want an affine transformation: x' = A @ (x - mu_y) such that x' has mean 0 and cov target_cov.
# So A @ cov_y @ A.T = target_cov.
# Solution: A = target_cov^{1/2} @ cov_y^{-1/2}.
# Use Cholesky: target_cov = L_t L_t^T, cov_y = L_y L_y^T.
# Then A = L_t @ inv(L_y).
L_t = np.linalg.cholesky(target_cov)
L_y = np.linalg.cholesky(cov_y)
A = L_t @ np.linalg.inv(L_y)
print("A:\n", A)

# Also compute the bias shift: the transformation is x' = A (x - mu_y) = A x - A mu_y.
# So when we replace x with x', the new conv1 bias should be old_b + old_w @ (-A mu_y)? Wait, careful.
# We want new_conv1(x) = old_conv1( x' ) = old_conv1( A x - A mu_y ).
# old_conv1 computes: old_w * input + old_b.
# So old_conv1( A x - A mu_y ) = old_w * (A x - A mu_y) + old_b = (old_w A) x + (old_b - old_w * A mu_y).
# Note: old_w * (A mu_y) means applying the convolution to a constant image with channel values A mu_y.
# For a convolution, the output for a constant input is (sum over spatial kernel of old_w) * (A mu_y).
# So we need to compute the per-channel sum of old_conv1_w over spatial dimensions.
# For each output channel o, the response to a constant input c is sum_{i,h,w} old_w[o,i,h,w] * c_i.
# So we can precompute the effective 1x1 weight matrix W_1x1[o, i] = sum_{h,w} old_w[o,i,h,w].
# Then old_w * (A mu_y) = W_1x1 @ (A mu_y).
old_w = W['conv1_w']  # (32, 3, 3, 5)
W_1x1 = np.sum(old_w, axis=(2,3))  # (32, 3)
bias_shift = W_1x1 @ (A @ mu_y)
print("bias_shift:", bias_shift)

# Now construct new conv1_w and conv1_b
# new_conv1_w[o, j, h, w] = sum_i old_w[o, i, h, w] * A[i, j]
new_conv1_w = np.einsum('oihw, ij -> ojh', old_w, A)  # wait, need to keep spatial dims: 'oihw, ij -> ojh'
# Actually, old_w shape (32, 3, 3, 5). A shape (3,3). We want new_w[o, j, h, w] = sum_i old_w[o,i,h,w] * A[i,j].
# So einsum('oihw, ij -> ojh', ...) would contract i and leave j, but the spatial dimensions? Let's do carefully:
# 'oihw' has axes: o, i, h, w. 'ij' has i, j. We want result with axes o, j, h, w.
new_conv1_w = np.einsum('oihw, ij -> ojh', old_w, A)  # This will produce (32, 3, 3, 5)? Wait, 'ojh' is missing w. Should be 'ojhw'.
# Let's do: result = np.einsum('oihw, ij -> ojh', old_w, A).shape => (32, 3, 3)? That loses w. Mistake.
# Use: 'oihw, ij -> ojh'? That's not right. Use 'oihw, ij -> ojh'? Actually, 'oihw' -> o, i, h, w. 'ij' -> i, j. We want o, j, h, w. So subscript: 'oihw, ij -> ojh'? No, that would try to sum over w? Let's just use tensordot or explicit loop.
# Simple: new_conv1_w = np.einsum('oihw, ij -> ojhw', old_w, A)
new_conv1_w = np.einsum('oihw, ij -> ojhw', old_w, A)
print("new_conv1_w shape:", new_conv1_w.shape)  # should be (32, 3, 3, 5)

new_conv1_b = W['conv1_b'] - bias_shift

# Build candidate
new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        new_weights[name] = new_conv1_w.astype(np.float64)
    elif name == 'conv1_b':
        new_weights[name] = new_conv1_b.astype(np.float64)
    else:
        new_weights[name] = arr.astype(np.float64)

np.savez('/work/answer_affine.npz', **new_weights)
print("Saved affine candidate.")
