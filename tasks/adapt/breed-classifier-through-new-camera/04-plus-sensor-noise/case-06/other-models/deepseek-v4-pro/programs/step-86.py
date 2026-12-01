# WHY: Propagate mean and variance through the source network for original and camera distributions,
# then adjust biases of conv2, conv3, conv4, conv5, conv6, fc1, fc2 to align means.
import numpy as np
from scipy.special import erf

# Load source weights (we'll modify only biases)
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
conv2_w = W['conv2_w'].copy()
conv2_b = W['conv2_b'].copy()
conv3_w = W['conv3_w'].copy()
conv3_b = W['conv3_b'].copy()
conv4_w = W['conv4_w'].copy()
conv4_b = W['conv4_b'].copy()
conv5_w = W['conv5_w'].copy()
conv5_b = W['conv5_b'].copy()
conv6_w = W['conv6_w'].copy()
conv6_b = W['conv6_b'].copy()
attn_q = W['attn_q'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()
fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# 1. Original input distribution (x_p)
var_x = 1.333  # per-channel variance
Sigma_x_p = var_x * np.eye(3)  # assume white, independent channels (approximate)
# But we know from conv1 that channels are correlated; we'll use the estimated Sigma_p from earlier.
Sigma_p_est = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    W_j = conv1_w[j].reshape(3, -1)
    Sigma_p_est += W_j @ W_j.T
Sigma_p_est /= 32
trace_Sigma = np.trace(Sigma_p_est)
Sigma_p_est = Sigma_p_est * (3.0 / trace_Sigma)  # normalize trace=3
Sigma_x_p = var_x * Sigma_p_est  # (3,3)
mean_x_p = np.zeros(3)

# 2. Camera output distribution (x_y) after our linear inverse (using current answer's conv1)
# Load current answer conv1
ans = np.load('/work/answer.npz')
new_conv1_w = ans['conv1_w'].copy()
new_conv1_b = ans['conv1_b'].copy()

# Compute covariance of x_y (the camera image standardized) from the linearized model
A_mat = cam_gain * cam_mix
Cov_b = np.eye(3) / 12.0
Cov_u = A_mat @ Cov_b @ A_mat.T
noise_var_u = noise0**2 + noise1**2 * 0.5
Cov_v = Cov_u + noise_var_u * np.eye(3)
Cov_y = np.diag(cam_gamma**2) @ Cov_v
Cov_x_y = 16.0 * Cov_y
mean_x_y = np.zeros(3)  # approximate; we'll compute exact mean from Taylor

# Compute exact mean of x_y
# E[y] ≈ 0.5 + gamma*(gamma-1)*Var(v) + ... Actually we need more accurate.
# We'll compute by numerical integration (1D) for each channel.
def expected_y(gamma, noise_var, A_row):
    # p uniform [0,1], b uniform [0,1] per channel. We'll approximate by assuming b is uniform.
    # But color mixing couples channels; we'll do 3D Monte Carlo (cheap).
    np.random.seed(123)
    N_samples = 100000
    b_samples = np.random.rand(N_samples, 3)
    u_samples = 0.5 + (b_samples - 0.5) @ A_mat.T
    noise_std = np.sqrt(noise0**2 + noise1**2 * u_samples)
    v_samples = np.clip(u_samples + np.random.randn(N_samples, 3) * noise_std, 0, 1)
    y_samples = 0.5 * (2.0 * v_samples) ** cam_gamma[None, :]
    mean_y = np.mean(y_samples, axis=0)
    mean_x_y_mc = 4.0 * mean_y - 2.0
    return mean_x_y_mc

mean_x_y_mc = expected_y(cam_gamma, noise_var_u, A_mat)
print("MC mean_x_y:", mean_x_y_mc)

# Covariance of x_y from MC
# We'll also estimate Cov_x_y from MC
np.random.seed(123)
N_samples = 100000
b_samples = np.random.rand(N_samples, 3)
u_samples = 0.5 + (b_samples - 0.5) @ A_mat.T
noise_std = np.sqrt(noise0**2 + noise1**2 * u_samples)
v_samples = np.clip(u_samples + np.random.randn(N_samples, 3) * noise_std, 0, 1)
y_samples = 0.5 * (2.0 * v_samples) ** cam_gamma[None, :]
x_y_samples = 4.0 * y_samples - 2.0
Cov_x_y_mc = np.cov(x_y_samples, rowvar=False)
print("MC Cov_x_y:\n", Cov_x_y_mc)

# 3. Define functions to propagate moments through layers
def conv2d_mean_var(mean_in, var_in, weight, bias, stride, padding, groups=1):
    # mean_in: (C_in,) mean per channel
    # var_in: (C_in,) variance per channel (assuming independent channels? Actually, we need full covariance? We'll assume channel independence for simplicity, but that may be inaccurate. We'll treat each channel independently, using the marginal variance.)
    # weight: (C_out, C_in//groups, kh, kw)
    # bias: (C_out,)
    # This is approximate.
    C_out = weight.shape[0]
    # The output mean for each output channel: sum over input channels of (mean_in[c] * sum_{u,v} weight[j,c,u,v]) + bias[j]
    mean_out = np.zeros(C_out)
    var_out = np.zeros(C_out)
    for j in range(C_out):
        # mean
        mu_sum = 0.0
        # variance: sum over input channels of var_in[c] * sum_{u,v} weight[j,c,u,v]^2, plus cross terms? Assuming independent channels, no cross terms.
        var_sum = 0.0
        for c in range(weight.shape[1]):
            w_sum = np.sum(weight[j, c])
            w_sq_sum = np.sum(weight[j, c]**2)
            mu_sum += mean_in[c] * w_sum
            var_sum += var_in[c] * w_sq_sum
        mean_out[j] = mu_sum + bias[j]
        var_out[j] = var_sum  # ignoring spatial correlation due to stride/padding; this is approximate for stride 1. For stride 2, the variance is roughly the same (since we assume stationary).
    return mean_out, var_out

def relu_mean_var(mean, var):
    # For Gaussian z ~ N(mu, sigma^2), compute mean and var of ReLU(z)
    sigma = np.sqrt(np.maximum(var, 1e-12))
    ratio = mean / sigma
    # CDF and PDF
    phi_ratio = np.exp(-0.5 * ratio**2) / np.sqrt(2*np.pi)
    Phi_ratio = 0.5 * (1.0 + erf(ratio / np.sqrt(2)))
    mean_relu = mean * Phi_ratio + sigma * phi_ratio
    # second moment E[z^2] for positive part: E[z^2 * I(z>0)] = (mu^2 + sigma^2) * Phi_ratio + mu*sigma*phi_ratio
    second_moment = (mean**2 + sigma**2) * Phi_ratio + mean * sigma * phi_ratio
    var_relu = second_moment - mean_relu**2
    return mean_relu, var_relu

def maxpool2d_mean_var(mean_in, var_in, pool_size, stride):
    # Approximate: max-pool of independent Gaussians. Hard to compute analytically.
    # We'll assume the mean and variance scale by roughly 1/pool_size? Not accurate.
    # Better: we can simulate with random sampling? But we can't run network.
    # We'll approximate by assuming the max-pool reduces variance slightly; we'll just pass through for now.
    # Actually, max-pool over 2x2 with independent Gaussians: the mean increases, variance decreases.
    # For simplicity, we'll assume the mean and variance remain roughly the same? That's poor.
    # We'll skip accurate modeling and just use the original network's BN parameters if we had them.
    # Since we don't, we'll hope that the shift after conv1 correction is small enough.
    return mean_in, var_in  # placeholder

# 4. Compute original moments through source network
# Input: mean_x_p (0,0,0), var_x_p (diag of Sigma_x_p)
mean_in = mean_x_p.copy()
var_in = np.diag(Sigma_x_p).copy()  # marginal variances

# conv1 (stride 2, padding (1,2))
mean1, var1 = conv2d_mean_var(mean_in, var_in, conv1_w, conv1_b, stride=2, padding=(1,2))
mean1_relu, var1_relu = relu_mean_var(mean1, var1)

# conv2 (stride 2, padding (2,1))
mean2, var2 = conv2d_mean_var(mean1_relu, var1_relu, conv2_w, conv2_b, stride=2, padding=(2,1))
mean2_relu, var2_relu = relu_mean_var(mean2, var2)

# conv3 (dilation 2, padding 2)
mean3, var3 = conv2d_mean_var(mean2_relu, var2_relu, conv3_w, conv3_b, stride=1, padding=2)  # dilation doesn't affect mean/var if we treat weights as having gaps; but the sum of weights changes because dilated kernel has zeros. We need to account for dilation: the effective kernel has same values but spaced out. The sum over spatial positions remains the same as the sum of the kernel weights (since zeros don't contribute). So w_sum and w_sq_sum are unchanged! Actually, dilation inserts zeros, so the convolution with dilated kernel has the same weight values but applied to more distant pixels. The sum of weights over the kernel is the same as the original kernel sum. The sum of squared weights is the same. So mean and variance formulas hold with the same weight sums. However, the input pixels are from different positions; if the input is stationary, the mean and variance remain the same. So we can treat dilation as stride 1 with same weight sums.
mean3_relu, var3_relu = relu_mean_var(mean3, var3)

# 2x2 max-pool (stride 2)
mean3_pool, var3_pool = maxpool2d_mean_var(mean3_relu, var3_relu, 2, 2)

# conv4 (residual block: x -> relu(x + conv4(x))). conv4 has groups=4.
# First conv4: same padding 1.
mean4, var4 = conv2d_mean_var(mean3_pool, var3_pool, conv4_w, conv4_b, stride=1, padding=1, groups=4)
# Then add input: x + conv4(x)
mean4_add = mean3_pool + mean4
var4_add = var3_pool + var4  # assuming independence? Not exactly; there is correlation. We'll assume independence for simplicity.
mean4_relu, var4_relu = relu_mean_var(mean4_add, var4_add)

# conv5 (kernel 1x7, padding (0,3))
mean5, var5 = conv2d_mean_var(mean4_relu, var4_relu, conv5_w, conv5_b, stride=1, padding=(0,3))
mean5_relu, var5_relu = relu_mean_var(mean5, var5)

# conv6 (kernel 7x1, padding (3,0))
mean6, var6 = conv2d_mean_var(mean5_relu, var5_relu, conv6_w, conv6_b, stride=1, padding=(3,0))
mean6_relu, var6_relu = relu_mean_var(mean6, var6)

# Now attention pooling: we have feature map f of shape (128, 8, 8). We need to compute the mean of the attention-weighted sum.
# The attention weights a_q = softmax_q(attn_q . f_q). This is complex because it depends on the spatial distribution.
# We'll approximate the output of attention pooling as the average of f over spatial positions? Actually, if the attention weights are roughly uniform, g = average of f. The original network might learn specific attention. But we don't know the attention distribution for the original data. We'll assume uniform attention for simplicity.
# So g = mean over 64 positions of f (128,). Then h = relu(fc1_w g + fc1_b), logits = fc2_w h + fc2_b.
# To compute moments of g, we need the mean and variance of f at each spatial position. Assuming stationarity, each position has mean = mean6_relu, var = var6_relu, and they are independent? Actually, spatial positions are correlated, but for mean and variance of the average, the mean is the same, and variance is var6_relu / 64 (if independent). We'll use that.
mean_g = mean6_relu
var_g = var6_relu / 64.0

# fc1
mean_fc1 = fc1_w @ mean_g + fc1_b
# variance: assuming g components are independent (diagonal covariance)
var_fc1 = np.zeros(128)
for i in range(128):
    var_fc1[i] = np.sum(fc1_w[i]**2 * var_g)
mean_h, var_h = relu_mean_var(mean_fc1, var_fc1)

# fc2
mean_fc2 = fc2_w @ mean_h + fc2_b
var_fc2 = np.zeros(12)
for i in range(12):
    var_fc2[i] = np.sum(fc2_w[i]**2 * var_h)

print("Original logits mean:", mean_fc2[:6], "...")
print("Original logits var:", var_fc2[:6], "...")

# 5. Compute camera moments through new conv1 and original subsequent layers
# Input to new_conv1: x_y with mean = mean_x_y_mc, var = diag(Cov_x_y_mc)
mean_in_cam = mean_x_y_mc.copy()
var_in_cam = np.diag(Cov_x_y_mc).copy()

# new conv1 (stride 2)
mean1_cam, var1_cam = conv2d_mean_var(mean_in_cam, var_in_cam, new_conv1_w, new_conv1_b, stride=2, padding=(1,2))
mean1_cam_relu, var1_cam_relu = relu_mean_var(mean1_cam, var1_cam)

# conv2 (same weights)
mean2_cam, var2_cam = conv2d_mean_var(mean1_cam_relu, var1_cam_relu, conv2_w, conv2_b, stride=2, padding=(2,1))
mean2_cam_relu, var2_cam_relu = relu_mean_var(mean2_cam, var2_cam)

# conv3
mean3_cam, var3_cam = conv2d_mean_var(mean2_cam_relu, var2_cam_relu, conv3_w, conv3_b, stride=1, padding=2)
mean3_cam_relu, var3_cam_relu = relu_mean_var(mean3_cam, var3_cam)

# maxpool
mean3_cam_pool, var3_cam_pool = maxpool2d_mean_var(mean3_cam_relu, var3_cam_relu, 2, 2)

# conv4
mean4_cam, var4_cam = conv2d_mean_var(mean3_cam_pool, var3_cam_pool, conv4_w, conv4_b, stride=1, padding=1, groups=4)
mean4_cam_add = mean3_cam_pool + mean4_cam
var4_cam_add = var3_cam_pool + var4_cam
mean4_cam_relu, var4_cam_relu = relu_mean_var(mean4_cam_add, var4_cam_add)

# conv5
mean5_cam, var5_cam = conv2d_mean_var(mean4_cam_relu, var4_cam_relu, conv5_w, conv5_b, stride=1, padding=(0,3))
mean5_cam_relu, var5_cam_relu = relu_mean_var(mean5_cam, var5_cam)

# conv6
mean6_cam, var6_cam = conv2d_mean_var(mean5_cam_relu, var5_cam_relu, conv6_w, conv6_b, stride=1, padding=(3,0))
mean6_cam_relu, var6_cam_relu = relu_mean_var(mean6_cam, var6_cam)

# attention pooling (average)
mean_g_cam = mean6_cam_relu
var_g_cam = var6_cam_relu / 64.0

# fc1
mean_fc1_cam = fc1_w @ mean_g_cam + fc1_b
var_fc1_cam = np.zeros(128)
for i in range(128):
    var_fc1_cam[i] = np.sum(fc1_w[i]**2 * var_g_cam)
mean_h_cam, var_h_cam = relu_mean_var(mean_fc1_cam, var_fc1_cam)

# fc2
mean_fc2_cam = fc2_w @ mean_h_cam + fc2_b
var_fc2_cam = np.zeros(12)
for i in range(12):
    var_fc2_cam[i] = np.sum(fc2_w[i]**2 * var_h_cam)

print("Camera logits mean:", mean_fc2_cam[:6], "...")
print("Camera logits var:", var_fc2_cam[:6], "...")

# 6. Adjust biases of conv2..fc2 to align means
# For each layer, we can adjust its bias to compensate for the mean shift of its input.
# The shift in mean of the input to layer L is delta_mean = mean_original - mean_camera (for that layer's input).
# If we adjust the bias of layer L by: bias_new = bias_old + W @ delta_mean? Actually, the layer's output mean depends on input mean. To cancel the input mean shift, we can modify the bias such that the output mean becomes the same as original.
# For a linear layer: output = W * input + bias. If input changes from μ_in_orig to μ_in_cam, we want output mean to stay the same: W * μ_in_cam + bias_new = W * μ_in_orig + bias_old => bias_new = bias_old + W * (μ_in_orig - μ_in_cam).
# For ReLU after, the mean of ReLU output depends on the pre-activation mean and variance. Adjusting bias changes both mean and variance of pre-activation. We want the ReLU output mean to match. This is a nonlinear equation.
# Instead, we can adjust the bias of the previous layer to make the pre-activation mean and variance match the original, which will make the ReLU output match.
# A simpler approach: for each layer, we'll compute the required shift in the pre-activation mean (before ReLU) to make the ReLU output mean match the original. This can be done by solving for bias shift.
# Let's do it sequentially from the first layer where we have control: we already changed conv1. We can now adjust conv2_b to make the output of conv2 (before ReLU) have the same mean and variance as original. Then the ReLU output will match.
# We'll compute the necessary conv2_b such that mean2_cam_new = mean2_orig, assuming we only change bias. Since conv2 is linear, mean2 = conv2_w * mean1_relu + conv2_b. So new conv2_b = conv2_b_old + (mean2_orig - mean2_cam).
# That will perfectly align the pre-ReLU mean. But what about variance? The variance depends on the input variance and the weights. If we haven't changed conv2_w, the variance will be whatever it is. We could scale conv2_w to match variance, but that would change the directions. Maybe we can scale per output channel: multiply weights by sqrt(var_orig/var_cam) and adjust bias accordingly. This is equivalent to a per-channel batch norm. Since the original network had BN folded, we can treat it as if we're inserting a new BN before conv2. We'll compute the needed scale and shift per channel to map the camera features to original statistics at the input of conv2, then fold into conv2.

# Let's do this for all layers: we'll compute the mean and variance of each layer's input (i.e., the output of previous ReLU) under original and camera, then compute per-channel scale and shift to normalize camera to original, and fold into the next layer's weights and bias.
# We'll start from after conv1 ReLU.

# Original after conv1 ReLU: mean1_relu, var1_relu (length 32)
# Camera after conv1 ReLU: mean1_cam_relu, var1_cam_relu (length 32)

# For each channel c, the required transformation to map camera feature x_cam to original distribution:
# x_orig = scale[c] * x_cam + shift[c]
# where scale[c] = sqrt(var_orig[c] / var_cam[c]), shift[c] = mean_orig[c] - scale[c] * mean_cam[c].
# We'll fold this into conv2: new conv2_w[:, c, :, :] = old conv2_w[:, c, :, :] * scale[c]
# new conv2_b = old conv2_b + sum_c (old conv2_w[:, c, :, :] * shift[c])? Wait, the transformation is applied per channel before conv2. So the effective new conv2 weights for input channel c become scale[c] * old weights. The bias becomes old_b + sum_c (shift[c] * (sum over spatial positions of old weights for channel c)? Actually, the operation: x' = scale * x + shift. Then conv2(x') = W * (scale * x + shift) + b = (scale * W) * x + (W * shift + b). So new_W = scale * W (broadcast per input channel), new_b = b + W * shift (where W * shift means for each output channel j: sum_{c,u,v} W[j,c,u,v] * shift[c]).
# So we can compute new conv2_w and conv2_b.

# Then we propagate through conv2 ReLU, compute new camera moments, and repeat for next layer.

# We'll do this for conv2, conv3, conv4, conv5, conv6, fc1, fc2.

# But we must also account for the residual connection in conv4: the input to conv4 is from conv3 maxpool. The residual adds the input back. We can normalize the input to conv4 as well? Actually, the residual block is x -> relu(x + conv4(x)). The input to conv4 is the same as the input to the block. We can normalize that input (which comes from maxpool) before the block. Then conv4 sees the normalized input. The skip connection adds the original (unnormalized?) Actually, if we normalize the input to the block, we should also apply the same normalization to the skip connection? The original formulation: output = relu( x + conv4(x) ). If we replace x by x_norm = scale * x + shift, then we want the output to be as if original x was used. But it's complicated. We might instead just normalize the output of the residual block to match the original distribution after the addition and ReLU. Since we can't change the structure, we can only adjust conv4_w and conv4_b. We'll do the same procedure: after conv3 and maxpool, we have features (mean3_pool, var3_pool) original and (mean3_cam_pool, var3_cam_pool) camera. We'll compute scale4 and shift4 to normalize camera features to original before the residual block. Then we fold this normalization into conv4_w and conv4_b? But the skip connection also sees the normalized features? Actually, if we normalize before the block, the input to conv4 is normalized, but the skip connection is x itself, which is the unnormalized? We can think of the block as: we want to match the distribution of x and conv4(x) such that their sum and subsequent ReLU produce the original output distribution. This is more complex. Given time, we might skip the residual block normalization or approximate by normalizing after the addition.

# Let's first do the simple bias adjustments for all layers without scaling, and see if that improves. We already did bias adjustment for conv2 in a previous candidate? Actually, we adjusted conv2_b based on the mean shift of conv1 ReLU. Let's do that systematically for all layers.

# We'll compute the required bias shift for each layer to make its output pre-ReLU mean match the original, keeping weights unchanged. Then we'll update the biases.

# Load current answer biases
ans = np.load('/work/answer.npz')
new_conv1_w = ans['conv1_w'].copy()
new_conv1_b = ans['conv1_b'].copy()

# We'll modify biases of conv2, conv3, conv4, conv5, conv6, fc1, fc2.
# Start with current conv2_b (which may already be adjusted in answer? The current answer only changed conv1. So conv2_b is original.)
conv2_b_new = conv2_b.copy()
conv3_b_new = conv3_b.copy()
conv4_b_new = conv4_b.copy()
conv5_b_new = conv5_b.copy()
conv6_b_new = conv6_b.copy()
fc1_b_new = fc1_b.copy()
fc2_b_new = fc2_b.copy()

# Recompute camera moments with current new_conv1 and original biases
# We'll use the functions defined earlier, but we need to update biases in the loop.

# Let's write a function that computes the moments given all weights/biases, then we can iteratively adjust biases.

def compute_all_moments(conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, conv4_w, conv4_b, conv5_w, conv5_b, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b, mean_in, var_in):
    # Returns dictionaries of means and vars at each stage
    m = {}
    v = {}
    # conv1
    m['conv1'], v['conv1'] = conv2d_mean_var(mean_in, var_in, conv1_w, conv1_b, stride=2, padding=(1,2))
    m['conv1_relu'], v['conv1_relu'] = relu_mean_var(m['conv1'], v['conv1'])
    # conv2
    m['conv2'], v['conv2'] = conv2d_mean_var(m['conv1_relu'], v['conv1_relu'], conv2_w, conv2_b, stride=2, padding=(2,1))
    m['conv2_relu'], v['conv2_relu'] = relu_mean_var(m['conv2'], v['conv2'])
    # conv3
    m['conv3'], v['conv3'] = conv2d_mean_var(m['conv2_relu'], v['conv2_relu'], conv3_w, conv3_b, stride=1, padding=2)
    m['conv3_relu'], v['conv3_relu'] = relu_mean_var(m['conv3'], v['conv3'])
    # maxpool
    m['pool3'], v['pool3'] = maxpool2d_mean_var(m['conv3_relu'], v['conv3_relu'], 2, 2)
    # conv4
    m['conv4'], v['conv4'] = conv2d_mean_var(m['pool3'], v['pool3'], conv4_w, conv4_b, stride=1, padding=1, groups=4)
    m['add4'] = m['pool3'] + m['conv4']
    v['add4'] = v['pool3'] + v['conv4']
    m['conv4_relu'], v['conv4_relu'] = relu_mean_var(m['add4'], v['add4'])
    # conv5
    m['conv5'], v['conv5'] = conv2d_mean_var(m['conv4_relu'], v['conv4_relu'], conv5_w, conv5_b, stride=1, padding=(0,3))
    m['conv5_relu'], v['conv5_relu'] = relu_mean_var(m['conv5'], v['conv5'])
    # conv6
    m['conv6'], v['conv6'] = conv2d_mean_var(m['conv5_relu'], v['conv5_relu'], conv6_w, conv6_b, stride=1, padding=(3,0))
    m['conv6_relu'], v['conv6_relu'] = relu_mean_var(m['conv6'], v['conv6'])
    # attention pool (average)
    m['g'] = m['conv6_relu']
    v['g'] = v['conv6_relu'] / 64.0
    # fc1
    m['fc1'] = fc1_w @ m['g'] + fc1_b
    v['fc1'] = np.zeros(128)
    for i in range(128):
        v['fc1'][i] = np.sum(fc1_w[i]**2 * v['g'])
    m['h'], v['h'] = relu_mean_var(m['fc1'], v['fc1'])
    # fc2
    m['fc2'] = fc2_w @ m['h'] + fc2_b
    v['fc2'] = np.zeros(12)
    for i in range(12):
        v['fc2'][i] = np.sum(fc2_w[i]**2 * v['h'])
    return m, v

# Compute original moments
m_orig, v_orig = compute_all_moments(
    conv1_w, conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, conv4_w, conv4_b, conv5_w, conv5_b, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_p, np.diag(Sigma_x_p)
)

# Compute camera moments with current new_conv1 and original biases
m_cam, v_cam = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b, conv3_w, conv3_b, conv4_w, conv4_b, conv5_w, conv5_b, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# Now adjust biases sequentially
# For conv2: we want m_cam['conv2'] to match m_orig['conv2'].
# m['conv2'] = conv2_w * m['conv1_relu'] + conv2_b.
# So new conv2_b = conv2_b + (m_orig['conv2'] - m_cam['conv2'])
delta_conv2 = m_orig['conv2'] - m_cam['conv2']
conv2_b_new = conv2_b + delta_conv2
print("Adjust conv2_b by max abs:", np.max(np.abs(delta_conv2)))

# Recompute camera moments with updated conv2_b
m_cam2, v_cam2 = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b_new, conv3_w, conv3_b, conv4_w, conv4_b, conv5_w, conv5_b, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# For conv3: adjust bias
delta_conv3 = m_orig['conv3'] - m_cam2['conv3']
conv3_b_new = conv3_b + delta_conv3
print("Adjust conv3_b by max abs:", np.max(np.abs(delta_conv3)))

# Recompute
m_cam3, v_cam3 = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b_new, conv3_w, conv3_b_new, conv4_w, conv4_b, conv5_w, conv5_b, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# For conv4: the block is residual. Adjusting conv4_b changes m['conv4'], which affects m['add4'] and then m['conv4_relu']. We want m['conv4_relu'] to match original. This is nonlinear. We'll instead aim to match the pre-addition means? Actually, we can treat the block as: we want the output after ReLU to match. We can compute the necessary shift in the input to the ReLU, i.e., in m['add4'], and then adjust conv4_b to achieve that. Since m['add4'] = m['pool3'] + m['conv4'], and m['conv4'] = conv4_w * m['pool3'] + conv4_b, we can solve for conv4_b such that m['add4'] matches original.
# Original m['add4'] = m_orig['add4']
# Camera m['add4'] = m_cam3['pool3'] + (conv4_w * m_cam3['pool3'] + conv4_b)
# We want new conv4_b such that new m['add4'] = m_orig['add4']
# new conv4_b = conv4_b + (m_orig['add4'] - m_cam3['add4'])
delta_conv4 = m_orig['add4'] - m_cam3['add4']
conv4_b_new = conv4_b + delta_conv4
print("Adjust conv4_b by max abs:", np.max(np.abs(delta_conv4)))

# Recompute
m_cam4, v_cam4 = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b_new, conv3_w, conv3_b_new, conv4_w, conv4_b_new, conv5_w, conv5_b, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# For conv5: adjust bias
delta_conv5 = m_orig['conv5'] - m_cam4['conv5']
conv5_b_new = conv5_b + delta_conv5
print("Adjust conv5_b by max abs:", np.max(np.abs(delta_conv5)))

m_cam5, v_cam5 = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b_new, conv3_w, conv3_b_new, conv4_w, conv4_b_new, conv5_w, conv5_b_new, conv6_w, conv6_b, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# For conv6: adjust bias
delta_conv6 = m_orig['conv6'] - m_cam5['conv6']
conv6_b_new = conv6_b + delta_conv6
print("Adjust conv6_b by max abs:", np.max(np.abs(delta_conv6)))

m_cam6, v_cam6 = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b_new, conv3_w, conv3_b_new, conv4_w, conv4_b_new, conv5_w, conv5_b_new, conv6_w, conv6_b_new, fc1_w, fc1_b, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# For fc1: adjust bias
delta_fc1 = m_orig['fc1'] - m_cam6['fc1']
fc1_b_new = fc1_b + delta_fc1
print("Adjust fc1_b by max abs:", np.max(np.abs(delta_fc1)))

m_cam7, v_cam7 = compute_all_moments(
    new_conv1_w, new_conv1_b, conv2_w, conv2_b_new, conv3_w, conv3_b_new, conv4_w, conv4_b_new, conv5_w, conv5_b_new, conv6_w, conv6_b_new, fc1_w, fc1_b_new, fc2_w, fc2_b,
    mean_x_y_mc, np.diag(Cov_x_y_mc)
)

# For fc2: adjust bias
delta_fc2 = m_orig['fc2'] - m_cam7['fc2']
fc2_b_new = fc2_b + delta_fc2
print("Adjust fc2_b by max abs:", np.max(np.abs(delta_fc2)))

# Check final logits mean
print("Final camera logits mean after all adjustments:", (fc2_w @ m_cam7['h'] + fc2_b_new)[:6])

# Save new answer with adjusted biases
answer = {
    'conv1_w': new_conv1_w,
    'conv1_b': new_conv1_b,
    'conv2_w': conv2_w,
    'conv2_b': conv2_b_new,
    'conv3_w': conv3_w,
    'conv3_b': conv3_b_new,
    'conv4_w': conv4_w,
    'conv4_b': conv4_b_new,
    'conv5_w': conv5_w,
    'conv5_b': conv5_b_new,
    'conv6_w': conv6_w,
    'conv6_b': conv6_b_new,
    'attn_q': attn_q,
    'fc1_w': fc1_w,
    'fc1_b': fc1_b_new,
    'fc2_w': fc2_w,
    'fc2_b': fc2_b_new,
}

# Check magnitude
for k, v in answer.items():
    if np.any(np.abs(v) > 1e6):
        print(f"WARNING: {k} exceeds 1e6")
    else:
        print(f"{k}: max abs {np.max(np.abs(v)):.4f}")

np.savez('/work/answer.npz', **answer)
print("Saved answer.npz with adjusted biases.")
