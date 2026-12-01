# WHY: Design a linear inverse of the camera (inverse gamma + inverse color + deblur) and absorb it into conv1.
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import convolve1d

# Load weights
W_all = {
    'conv1_w': W['conv1_w'].copy(),
    'conv1_b': W['conv1_b'].copy(),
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

cam_mix = W['cam_mix']  # (3,3)
cam_gain = W['cam_gain'][0]  # scalar
cam_gamma = W['cam_gamma']  # (3,)
cam_blur = W['cam_blur']  # (11,)
cam_noise = W['cam_noise']  # (2,)

# 1. Compute A = cam_gain * cam_mix
A = cam_gain * cam_mix
print("A:", A)
print("A condition number:", np.linalg.cond(A))
# Inverse of A
A_inv = np.linalg.inv(A)
print("A_inv:", A_inv)

# 2. D = diag(1/gamma)
D = np.diag(1.0 / cam_gamma)
print("D:", D)

# 3. M_prime = A_inv @ D   (matrix from x_net to x_est: x_est = G * (M_prime x_net))
M_prime = A_inv @ D
print("M_prime:", M_prime)

# 4. Design deblurring filter g from blur h
h = cam_blur.astype(np.float64)
h = h / h.sum()
L = 64
H_ft = np.fft.rfft(h, n=L)
eps = 0.2  # regularization
G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + eps)
g_full = np.fft.irfft(G_ft, n=L)
mid = L // 2
g = g_full[mid-5:mid+6]  # length 11
# Normalize such that sum(g) = 1 (preserves constant)
g = g / g.sum()
# Also scale so that (g * h) center is close to 1? We'll keep sum=1.
print("g sum:", g.sum())
# Compute g * h to check
conv_gh = np.convolve(g, h, mode='full')
center = len(conv_gh)//2
print("(g*h) center value:", conv_gh[center])
print("g values:", g)

# 5. Build 2D separable filter G = g * g^T
# We'll apply it to each channel independently.

# 6. Compose new conv1_w
conv1_w = W_all['conv1_w']  # (32, 3, 3, 5)
new_conv1_w = np.zeros_like(conv1_w)

# For each output channel j, input channel d:
# H_{j,d} = sum_c M_prime[c,d] * (conv1_w_{j,c} * G)
# where * is 2D convolution, and we want result shape (3,5).
# We'll do full convolution then take central 3x5.

# Precompute G as 2D array: G2 = np.outer(g, g)  # shape (11,11)
G2 = np.outer(g, g)
print("G2 shape:", G2.shape)

for j in range(32):
    for d in range(3):
        # temp = sum_c M_prime[c,d] * conv1_w[j,c]
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_prime[c, d] * conv1_w[j, c]
        # Convolve temp with G2 using 'full', then slice center 3x5
        full_conv = convolve2d(temp, G2, mode='full')  # shape (3+11-1, 5+11-1) = (13,15)
        # Take central 3x5: rows 5 to 8? Let's compute: center of 13 is index 6 (0..12). For 3 rows, take rows 5,6,7.
        # center of 15 is index 7 (0..14). For 5 columns, take columns 5,6,7,8,9.
        # So slice: rows 5:8, cols 5:10.
        central = full_conv[5:8, 5:10]  # shape (3,5)
        new_conv1_w[j, d] = central

# Bias unchanged
new_conv1_b = conv1_b.copy()

print("New conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())

# 7. Save answer
answer = {
    'conv1_w': new_conv1_w,
    'conv1_b': new_conv1_b,
    'conv2_w': W_all['conv2_w'],
    'conv2_b': W_all['conv2_b'],
    'conv3_w': W_all['conv3_w'],
    'conv3_b': W_all['conv3_b'],
    'conv4_w': W_all['conv4_w'],
    'conv4_b': W_all['conv4_b'],
    'conv5_w': W_all['conv5_w'],
    'conv5_b': W_all['conv5_b'],
    'conv6_w': W_all['conv6_w'],
    'conv6_b': W_all['conv6_b'],
    'attn_q': W_all['attn_q'],
    'fc1_w': W_all['fc1_w'],
    'fc1_b': W_all['fc1_b'],
    'fc2_w': W_all['fc2_w'],
    'fc2_b': W_all['fc2_b'],
}

np.savez('/work/answer.npz', **answer)
print("Saved answer.npz")
