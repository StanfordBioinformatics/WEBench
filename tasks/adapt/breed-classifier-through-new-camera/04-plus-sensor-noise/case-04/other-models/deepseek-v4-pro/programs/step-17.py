# WHY: Debug the deblur and color correction by computing the ideal inverse filter and extracting 3x5 kernel.
import numpy as np

cam_blur = W['cam_blur']  # 11
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

# 1D blur frequency response
h = cam_blur
M = 128  # FFT size
H1 = np.fft.fft(h, n=M)  # complex
# 2D blur
H2 = np.outer(H1, H1)  # M x M

# Regularized inverse
eps = 0.01
H2_inv = np.conj(H2) / (np.abs(H2)**2 + eps)

# Test with a simple old kernel: just one channel, say average kernel
old_kernel = np.random.randn(3,5) * 0.1  # placeholder
# Actually use a real old kernel
old_conv1_w = W['conv1_w']  # (32, 3, 3, 5)
# Take first output channel, first input channel
w = old_conv1_w[0, 0]  # shape (3,5)
print("Old kernel w:\n", w)

# Pad w to M x M, centered
w_pad = np.zeros((M, M))
ch = M // 2
cw = M // 2
w_pad[ch-1:ch+2, cw-2:cw+3] = w  # 3 rows, 5 cols

# FFT of w
W_fft = np.fft.fft2(w_pad)

# Ideal K FFT = W_fft * H2_inv
K_fft = W_fft * H2_inv

# Inverse FFT to get spatial K
K_spatial = np.fft.ifft2(K_fft).real

# Shift so that center is at (ch, cw)? Actually ifft2 puts origin at (0,0). fftshift moves zero frequency to center.
K_spatial_shifted = np.fft.fftshift(K_spatial)

# Extract central 3x5
K_extracted = K_spatial_shifted[ch-1:ch+2, cw-2:cw+3]
print("Extracted K (central 3x5):\n", K_extracted)
print("Max abs of extracted K:", np.max(np.abs(K_extracted)))

# Check the full K_spatial_shifted energy
print("Energy of full K:", np.sum(K_spatial_shifted**2))
print("Energy of extracted K:", np.sum(K_extracted**2))
print("Max of full K:", np.max(K_spatial_shifted), "Min:", np.min(K_spatial_shifted))

# Also check if H2_inv is correct: the 2D inverse filter should be separable.
# Compute 1D inverse filter
H1_inv = np.conj(H1) / (np.abs(H1)**2 + np.sqrt(eps))  # use same eps?
d1 = np.fft.ifft(H1_inv).real
d1_shifted = np.fft.fftshift(d1)
print("1D deblur filter central 11:", d1_shifted[M//2-5:M//2+6])
print("1D deblur filter sum:", d1_shifted.sum())
