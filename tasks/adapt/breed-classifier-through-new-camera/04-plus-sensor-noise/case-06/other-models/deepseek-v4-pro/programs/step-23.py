# WHY: Compute optimal pointwise linear inverse of the color+gamma+noise part under uniform p distribution,
# then combine with deblur filter and absorb into conv1.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d

# Camera parameters
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_blur = W['cam_blur'] / W['cam_blur'].sum()
cam_noise = W['cam_noise']

A = cam_gain * cam_mix
h = cam_blur

# 1. Optimal linear inverse for pointwise part: estimate b from y, where
# y = 0.5*(2*clip(0.5 + A(b-0.5), 0,1))^gamma + noise? Actually noise is added to v: v = clip(u + noise, 0,1).
# We'll sample b uniformly in [0,1]^3, add noise, compute y, then linear regression.
np.random.seed(123)
N_samples = 200000
b_samples = np.random.rand(N_samples, 3)  # uniform
u_samples = 0.5 + (b_samples - 0.5) @ A.T
# noise
noise_std = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_samples)
noise_samples = np.random.randn(N_samples, 3) * noise_std
v_samples = np.clip(u_samples + noise_samples, 0.0, 1.0)
y_samples = 0.5 * (2.0 * v_samples) ** cam_gamma[None, :]

# Compute linear regression: b ≈ y @ M.T + c
Y = y_samples
B = b_samples
# Add intercept
Y_aug = np.hstack([Y, np.ones((N_samples, 1))])
coeff = np.linalg.lstsq(Y_aug, B, rcond=None)[0]
M = coeff[:3, :].T  # (3,3) such that b_pred = y @ M.T + c
c = coeff[3, :]
print("Optimal pointwise linear inverse M:")
print(M)
print("c:", c)

# 2. Design deblur filter g via Wiener with regularization tailored to uniform distribution? We'll keep the previous g from Wiener with eps=0.05.
L = 64
H_ft = np.fft.rfft(h, n=L)
eps = 0.05
G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + eps)
g_full = np.fft.irfft(G_ft, n=L)
mid = L // 2
g = g_full[mid-5:mid+6]
g = g / g.sum()
print("g sum:", g.sum())
# Check convolution
conv_gh = np.convolve(g, h, mode='full')
center = len(conv_gh)//2
print("(g*h) center:", conv_gh[center])

# 3. Compose the overall linear transformation from y to p_est (standardized).
# We want: p_est = deblur( M y + c )? Actually, the pointwise inverse gives b_est = M y + c.
# Then we deblur b_est to get p_est: p_est = g * b_est (spatially).
# Since both are linear, we can combine: p_est = g * (M y + c) = (g * M y) + (g * c). Since c is constant, g * c = c (if sum(g)=1). So p_est = M (g * y) + c.
# So we can first apply deblur g to each channel of y, then apply color matrix M and bias c.
# In terms of standardised x: x_y = 4y - 2, x_p_est = 4p_est - 2 = 4(M (g * y) + c) - 2.
# Let's express in terms of x_y: y = 0.25 x_y + 0.5.
# So x_p_est = 4 M (g * (0.25 x_y + 0.5)) + 4c - 2
# = M (g * x_y) + 2 M (g * 1) + 4c - 2, where 1 is a constant image of ones.
# Since g * 1 = 1 (if sum(g)=1), this simplifies to:
# x_p_est = M (g * x_y) + (2 M 1 + 4c - 2).
# So the transformation is a spatial convolution with g per channel, then a channel mixing M, plus a constant bias per channel.

# To absorb into conv1, we want new_conv1 to compute ReLU( source_conv1_linear( x_p_est ) ).
# source_conv1_linear(x) = conv1_w * x + conv1_b.
# So new_conv1_linear(x_y) = conv1_w * ( M (g * x_y) + bias_p ) + conv1_b
# = (conv1_w * M) (g * x_y) + conv1_w * bias_p + conv1_b, where * denotes appropriate convolution and channel mixing.
# Specifically, for each output channel j, the term conv1_w * bias_p means sum_c conv1_w[j,c] * bias_p[c] (since bias_p is constant per channel, the convolution with the kernel reduces to sum over spatial positions of the kernel times the constant, i.e., bias_p[c] * sum_{u,v} conv1_w[j,c,u,v]).
# So we can implement new_conv1 as:
# new_conv1_w[j, c] = (g * sum_d M[c,d] * source_conv1_w[j, d])? Wait, let's derive carefully.

# Source conv1: for output j, input x_p (3 channels).
# output_j = ReLU( sum_c (source_conv1_w[j,c] * x_p_c) + source_conv1_b[j] )
# where * is 2D convolution with stride 2.

# Substitute x_p = M (g * x_y) + bias_p, where bias_p = 2 M 1 + 4c - 2? Actually, x_p = M (g * x_y) + B, where B is a vector of constants (per channel).
# Then sum_c source_conv1_w[j,c] * x_p_c = sum_c source_conv1_w[j,c] * ( sum_d M[c,d] (g * x_y_d) + B[c] )
# = sum_d ( sum_c M[c,d] source_conv1_w[j,c] ) * (g * x_y_d) + sum_c B[c] (source_conv1_w[j,c] * 1)
# = sum_d ( g * sum_c M[c,d] source_conv1_w[j,c] ) * x_y_d + sum_c B[c] (source_conv1_w[j,c] * 1)

# So the effective new kernel for input channel d is: new_conv1_w[j,d] = g * ( sum_c M[c,d] source_conv1_w[j,c] ) (with stride 2).
# The bias becomes: new_conv1_b[j] = source_conv1_b[j] + sum_c B[c] * (sum_{u,v} source_conv1_w[j,c,u,v]).
# This matches our earlier approach but with different M and an added constant B.

# Compute B:
# x_p = 4p - 2, y = (p - 0.5)/0.25? Actually, we want p_est in [0,1], then x_p_est = 4p_est - 2.
# p_est = M y + c (with y in [0,1]).
# So x_p_est = 4(M y + c) - 2 = 4M y + 4c - 2.
# And x_y = 4y - 2 => y = (x_y + 2)/4.
# Substitute: x_p_est = 4M ((x_y + 2)/4) + 4c - 2 = M x_y + 2M + 4c - 2.
# So B = 2M 1 + 4c - 2? Actually B is the constant added to M x_y: x_p_est = M x_y + (2M 1 + 4c - 2). Here 1 is the vector of ones (since M times the scalar 2). But careful: M x_y where x_y is a vector per pixel. The constant term is per channel: B_c = 2 sum_d M[c,d] + 4c[c] - 2.
B = 2 * M.sum(axis=1) + 4 * c - 2
print("B:", B)

# Now apply to conv1
conv1_w = W['conv1_w'].copy()  # (32,3,3,5)
conv1_b = W['conv1_b'].copy()

new_conv1_w = np.zeros_like(conv1_w)
# We need to convolve the kernel with g (separable) to implement g * kernel.
# Since the kernel is 3x5, we do full convolution with g (11) and take central 3x5.
# But here we need to apply g to the kernel that is a combination of M and source conv1_w.
# We'll do exactly as before: for each j, d, compute temp = sum_c M[c,d] * source_conv1_w[j,c], then convolve with G2 = outer(g,g), take central 3x5.
G2 = np.outer(g, g)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# Bias
new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += B[c] * np.sum(conv1_w[j, c])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate4
answer = {
    'conv1_w': new_conv1_w,
    'conv1_b': new_conv1_b,
    'conv2_w': W['conv2_w'].copy(),
    'conv2_b': W['conv2_b'].copy(),
    'conv3_w': W['conv3_w'].copy(),
    'conv3_b': W['conv3_b'].copy(),
    'conv4_w': W['conv4_w'].copy(),
    'conv4_b': W['conv4_b'].copy(),
    'conv5_w': W['conv5_w'].copy(),
    'conv5_b': W['conv5_b'].copy(),
    'conv6_w': W['conv6_w'].copy(),
    'conv6_b': W['conv6_b'].copy(),
    'attn_q': W['attn_q'].copy(),
    'fc1_w': W['fc1_w'].copy(),
    'fc1_b': W['fc1_b'].copy(),
    'fc2_w': W['fc2_w'].copy(),
    'fc2_b': W['fc2_b'].copy(),
}
np.savez('/work/candidate4.npz', **answer)
print("Saved candidate4.npz")
