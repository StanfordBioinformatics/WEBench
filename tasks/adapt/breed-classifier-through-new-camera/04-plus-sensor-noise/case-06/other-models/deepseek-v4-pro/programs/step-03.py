# WHY: Design new weights for the first layer by learning a linear inverse camera (deblur + color matrix) from synthetic images,
# then absorb it into conv1. Keep the rest of the source network.
import numpy as np
from scipy.signal import convolve, convolve2d
from scipy.ndimage import convolve1d
import sys

# Load arrays from preloaded W
conv1_w = W['conv1_w'].copy()  # (32, 3, 3, 5)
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

cam_mix = W['cam_mix']  # (3,3)
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']  # (3,)
cam_blur = W['cam_blur']  # (11,)
cam_noise = W['cam_noise']  # (2,)

# --- 1. Design deblurring filter g from blur kernel h ---
h = cam_blur.astype(np.float64)
# Ensure h sums to 1
h = h / h.sum()
# We'll design a filter g of length 11 that approximately inverts h.
# Use frequency domain with Wiener regularization.
L = 64  # image size
H_ft = np.fft.rfft(h, n=L)
eps = 0.05  # regularization to limit noise amplification
G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + eps)
g_full = np.fft.irfft(G_ft, n=L)
# Take the center 11 taps (since h is symmetric, g should be symmetric)
mid = L // 2
g = g_full[mid-5:mid+6]  # length 11
# Ensure g sums to 1? Actually, for deblurring, we don't need sum=1.
# Normalize to have g * h approximate delta: we can scale so that (g*h)[0] = 1?
# We'll just use as is, but we can normalize: compute the convolution of g and h and see peak.
g = g / np.sum(g * h)  # scale so that center of g*h is 1
print("g kernel:", g)

# --- 2. Generate synthetic images p ---
np.random.seed(42)
n_images = 2000
img_h = img_w = 64
p_imgs = np.zeros((n_images, 3, img_h, img_w), dtype=np.float64)
for i in range(n_images):
    for c in range(3):
        # Generate smooth random field: white noise -> Gaussian filter -> normalize to [0,1]
        x = np.random.randn(img_h, img_w)
        # Smooth with sigma=2
        from scipy.ndimage import gaussian_filter
        x = gaussian_filter(x, sigma=2.0)
        # Normalize to [0,1] using min-max
        x_min = x.min()
        x_max = x.max()
        if x_max > x_min:
            x = (x - x_min) / (x_max - x_min)
        else:
            x = np.full_like(x, 0.5)
        p_imgs[i, c] = x
print("Generated synthetic p images.")

# --- 3. Apply camera (no noise) to get y, then deblur y ---
def apply_camera(p_imgs):
    # p_imgs: (N, 3, H, W) in [0,1]
    N, C, H, W = p_imgs.shape
    # Blur: separable, reflect padding
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            # pad with reflect
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            # convolve along height then width
            # along height: convolve each column with h
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            # along width
            temp = convolve1d(temp, h, axis=1, mode='constant')
            # crop to original size (remove padding)
            b[i,c] = temp[pad:-pad, pad:-pad]
    # Color mix and gain
    A = cam_gain * cam_mix  # 3x3
    # u = 0.5 + A (b - 0.5)
    b_centered = b - 0.5  # (N,3,H,W)
    # Apply A per pixel: reshape
    b_centered_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)  # (N*H*W, 3)
    u_centered_flat = b_centered_flat @ A.T  # (N*H*W, 3)
    u_flat = u_centered_flat + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    # Clipping to [0,1] (no noise, but clipping still happens)
    u = np.clip(u, 0.0, 1.0)
    # Gamma: y_c = 0.5 * (2 v_c)^gamma_c
    v = u  # no noise
    y = np.empty_like(v)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * v[:,c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera(p_imgs)
print("Applied camera.")

# Deblur y with g
y_deblur = np.empty_like(y_imgs)
for i in range(n_images):
    for c in range(3):
        # pad
        pad = 5
        y_pad = np.pad(y_imgs[i,c], pad, mode='reflect')
        # convolve with g along height then width
        temp = convolve1d(y_pad, g, axis=0, mode='constant')
        temp = convolve1d(temp, g, axis=1, mode='constant')
        y_deblur[i,c] = temp[pad:-pad, pad:-pad]
print("Applied deblurring.")

# --- 4. Compute linear regression: x_p = M x_y_deblur + b ---
x_p = 4.0 * p_imgs - 2.0
x_y_deblur = 4.0 * y_deblur - 2.0

# Flatten pixels
X = x_p.transpose(0,2,3,1).reshape(-1, 3)  # (N*H*W, 3)
Y = x_y_deblur.transpose(0,2,3,1).reshape(-1, 3)

# Solve least squares: X ≈ Y @ M.T + b
# We want X = Y @ M.T + b, so X_c = sum_d M_{c,d} Y_d + b_c
# This is a linear regression per output channel.
M = np.empty((3,3), dtype=np.float64)
b_vec = np.empty(3, dtype=np.float64)
for c in range(3):
    # Build design matrix: Y columns (3) plus intercept
    A_design = np.hstack([Y, np.ones((Y.shape[0], 1))])
    coeff, _, _, _ = np.linalg.lstsq(A_design, X[:, c], rcond=None)
    M[c] = coeff[:3]
    b_vec[c] = coeff[3]
print("Fitted M:", M)
print("Fitted b:", b_vec)

# --- 5. Modify conv1 weights ---
# conv1_w shape: (32, 3, 3, 5)
# We want new_conv1_w_{j,d} = g * ( sum_c M[c,d] * source_conv1_w_{j,c} )
# where * is 2D convolution with g separably, and we keep size 3x5 by using 'same' mode.
new_conv1_w = np.zeros_like(conv1_w)
# g is 1D; for 2D separable convolution, we can apply g along axis 0 then axis 1 with mode='same'? 
# But scipy.signal.convolve2d with full then truncate to original shape? Let's do it manually:
# We'll convolve with g along height, then width, using mode='same' to keep size.
from scipy.ndimage import convolve1d
for j in range(32):
    for d in range(3):
        # temp = sum_c M[c,d] * source_conv1_w[j,c]   (3x5)
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c,d] * conv1_w[j,c]
        # Convolve with g along height (axis 0) with mode='constant' (since we use reflect in camera, but for kernel we just need spatial)
        # Actually, we are convolving the kernel itself, not the image. We want to apply g to the kernel to get the effective kernel.
        # The operation is: H = g * temp, where * is full convolution, then we take the central 3x5.
        # We can compute full convolution and then slice.
        # Full convolution of temp (3x5) with g (11) gives size (3+11-1)=13 by (5+11-1)=15.
        # We want the central 3x5.
        # Let's do full convolution with g along each axis.
        # First convolve temp with g along axis 0 (height): temp2 = convolve1d(temp, g, axis=0, mode='full') -> (13, 5)
        temp2 = convolve1d(temp, g, axis=0, mode='full')
        # Then along axis 1 (width): temp3 = convolve1d(temp2, g, axis=1, mode='full') -> (13, 15)
        temp3 = convolve1d(temp2, g, axis=1, mode='full')
        # Now take the central 3x5. Center of 13 is index 6 (0..12), so start at 6-1=5? Actually, we want 3 rows centered.
        # Let's compute offsets: original temp had shape 3x5. After full convolution with g (length 11), the output has shape (3+11-1)=13 by (5+11-1)=15.
        # The center of the output corresponds to the same "delay" as the original kernel. The original kernel's center is at (1,2) (0-indexed).
        # In the full convolution output, the element corresponding to original center is at index (1+5, 2+5) = (6, 7) if g has 5 taps on each side.
        # So the central 3x5 region around that would be rows 5,6,7 and columns 5,6,7,8,9? Let's just take slices that keep the spatial alignment.
        # A simple way: use 'same' mode in convolve1d? 'same' mode returns the central part of the full convolution with the same size as the first argument.
        # If we do temp_same = convolve1d(temp, g, axis=0, mode='same'), that returns an array of same shape (3,5) but it's not the full convolution truncated; it's the central part of the full convolution.
        # That is exactly what we want! Because 'same' gives the central part of the full convolution.
        # So we can just do:
        temp_same = convolve1d(temp, g, axis=0, mode='same')
        temp_same = convolve1d(temp_same, g, axis=1, mode='same')
        # That yields a (3,5) array.
        new_conv1_w[j,d] = temp_same

# Adjust bias: new_b[j] = source_b[j] + sum_c (sum_{u,v} source_conv1_w[j,c]) * b_vec[c]
new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += np.sum(conv1_w[j,c]) * b_vec[c]
    new_conv1_b[j] += extra

print("Modified conv1 weights.")

# --- 6. Assemble answer ---
# Keep all other weights as source
answer = {
    'conv1_w': new_conv1_w,
    'conv1_b': new_conv1_b,
    'conv2_w': conv2_w,
    'conv2_b': conv2_b,
    'conv3_w': conv3_w,
    'conv3_b': conv3_b,
    'conv4_w': conv4_w,
    'conv4_b': conv4_b,
    'conv5_w': conv5_w,
    'conv5_b': conv5_b,
    'conv6_w': conv6_w,
    'conv6_b': conv6_b,
    'attn_q': attn_q,
    'fc1_w': fc1_w,
    'fc1_b': fc1_b,
    'fc2_w': fc2_w,
    'fc2_b': fc2_b,
}

# Save
np.savez('/work/answer.npz', **answer)
print("Saved answer.npz")
