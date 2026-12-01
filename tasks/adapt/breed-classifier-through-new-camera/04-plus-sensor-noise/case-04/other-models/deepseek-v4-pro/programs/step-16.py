# WHY: Implement the deblur+color inverse filter design and create candidate.
import numpy as np

# Load camera parameters
cam_blur = W['cam_blur']  # 11
cam_mix = W['cam_mix']    # 3,3
cam_gain = W['cam_gain'][0]  # scalar
cam_gamma = W['cam_gamma']   # 3
cam_noise = W['cam_noise']   # 2

# Compute J0 = G * diag(gamma) * M
G = cam_gain
M = cam_mix
gamma = cam_gamma
J0 = G * np.diag(gamma) @ M
print("J0:\n", J0)
J0_inv = np.linalg.inv(J0)
print("J0_inv:\n", J0_inv)

# The channel mixing matrix for the old filters: we need to apply J0^{-T} to old filters.
# As derived, new filter for new channel c' = sum_{old c} (J0^{-1})_{old c, new c'} W_old[o, old c].
# So we can just use C = J0_inv (3x3) and contract: new[o,i] = sum_j C[j,i] old[o,j].
C = J0_inv

# Compute deblur filter
h = cam_blur  # 11
M_fft = 128  # FFT size

# 1D frequency response
H1 = np.fft.fft(h, n=M_fft)  # length M_fft
H2 = np.outer(H1, H1)  # M_fft x M_fft
# Regularized inverse
eps = 0.001
G_deblur = np.conj(H2) / (np.abs(H2)**2 + eps)
# Inverse FFT to get spatial deblur filter
d_2d = np.fft.ifft2(G_deblur).real  # M_fft x M_fft
# Shift so that center is at (0,0)? Actually ifft2 returns with origin at (0,0). We'll fftshift to center.
d_2d_shifted = np.fft.fftshift(d_2d)
# Check sum of deblur filter (should be close to 1)
print("Deblur filter sum:", d_2d_shifted.sum())
print("Deblur filter max:", d_2d_shifted.max(), "min:", d_2d_shifted.min())

# Load old conv1 weights
old_conv1_w = W['conv1_w'].copy()  # (32, 3, 3, 5)
old_conv1_b = W['conv1_b'].copy()  # (32,)
print("old_conv1_w shape:", old_conv1_w.shape)

# Prepare new conv1 weight array
new_conv1_w = np.zeros_like(old_conv1_w)

# For each output channel
for o in range(32):
    # For each new input channel (0..2)
    for i in range(3):
        # Compute the mixed old filter for this (o,i) combination
        # W_int = sum_j C[j,i] old_conv1_w[o, j]
        w_int = np.zeros((3,5), dtype=np.float64)
        for j in range(3):
            w_int += C[j,i] * old_conv1_w[o, j]
        
        # Now convolve w_int with the deblur filter d_2d_shifted?
        # Actually, we want the ideal filter: ideal = w_int * d_2d (convolution).
        # We can do this by FFT: zero-pad w_int to M_fft x M_fft, multiply by G_deblur, then ifft.
        # But careful: w_int is a small 3x5 filter. We need to place it in the center of a M_fft x M_fft array.
        w_int_pad = np.zeros((M_fft, M_fft), dtype=np.float64)
        # Center of M_fft array
        ch = M_fft // 2
        cw = M_fft // 2
        # w_int center is at (1,2) (0-indexed). So top-left of w_int should go at ch-1, cw-2.
        h_start = ch - 1
        w_start = cw - 2
        w_int_pad[h_start:h_start+3, w_start:w_start+5] = w_int
        
        # FFT
        W_int_fft = np.fft.fft2(w_int_pad)
        # Apply deblur
        W_ideal_fft = G_deblur * W_int_fft
        # Inverse FFT
        w_ideal = np.fft.ifft2(W_ideal_fft).real
        # Shift to center
        w_ideal_shifted = np.fft.fftshift(w_ideal)
        # Extract central 3x5
        new_conv1_w[o, i] = w_ideal_shifted[ch-1:ch+2, cw-2:cw+3]  # rows: 63,64,65; cols: 62..66 (5 columns)
        
# Check new weights stats
print("New conv1_w max abs:", np.max(np.abs(new_conv1_w)))
print("New conv1_w min:", np.min(new_conv1_w))

# Keep old bias for now
new_conv1_b = old_conv1_b.copy()

# Create candidate
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        candidate[name] = new_conv1_w
    elif name == 'conv1_b':
        candidate[name] = new_conv1_b
    else:
        candidate[name] = W[name].copy()

np.savez('/work/candidate_deblur.npz', **candidate)
print("Saved candidate_deblur.npz")
