# WHY: Compute the optimal first-layer weights using the linearized camera model and an assumed 1/f^2 spatial power spectrum.
import numpy as np
from scipy.signal import convolve2d, correlate2d

# Camera parameters
cam_blur = W['cam_blur']  # 11
cam_mix = W['cam_mix']    # 3,3
cam_gain = W['cam_gain'][0]  # scalar
cam_gamma = W['cam_gamma']   # 3
cam_noise = W['cam_noise']   # 2

# Build linearized matrices
G = cam_gain
M = cam_mix
gamma = cam_gamma
Gamma = np.diag(gamma)
J0 = G * Gamma @ M  # 3x3
J0_inv = np.linalg.inv(J0)

# Noise variance in x_y per channel
s2 = cam_noise[0]**2 + cam_noise[1]**2 * 0.5
var_n = (4 * gamma)**2 * s2  # shape (3,)
print("var_n:", var_n)

# Assumed color covariance of x_p
var_xp = 1.33  # approximate variance of standardized natural images
corr = 0.9
C_xp = var_xp * np.array([[1.0, corr, corr],
                           [corr, 1.0, corr],
                           [corr, corr, 1.0]])
print("C_xp:\n", C_xp)

# Spatial power spectrum model: S(f) = 1/(f^2 + f0^2)
# We'll work on a grid of size 64x64 for the image, but we need autocorrelation at small lags.
# Let's use a larger grid to avoid boundary effects.
N = 128  # FFT size
freqs_1d = np.fft.fftfreq(N)
fy, fx = np.meshgrid(freqs_1d, freqs_1d, indexing='ij')
f = np.sqrt(fy**2 + fx**2)
f0 = 0.05  # small constant
S = 1.0 / (f**2 + f0**2)
# Normalize so that sum(S)/N^2 = 1 (unit variance for spatial part)
S = S / (np.sum(S) / N**2)
# Check variance
print("Spatial variance (should be 1):", np.sum(S)/N**2)

# Spatial autocorrelation of x_p (assuming same for all channels)
R_spatial = np.fft.ifft2(S).real  # inverse FFT gives autocorrelation (with zero lag at (0,0))
# fftshift to center zero lag
R_spatial = np.fft.fftshift(R_spatial)
print("R_spatial shape:", R_spatial.shape)
print("R_spatial[0,0] (should be ~1):", R_spatial[N//2, N//2])

# Blur kernel 2D autocorrelation
h = cam_blur
# 2D blur kernel: separable, so h2d = outer(h, h)
h2d = np.outer(h, h)
# Autocorrelation of blur kernel: correlate2d(h2d, h2d, mode='full')
R_h = correlate2d(h2d, h2d, mode='full')
# R_h shape (21,21)
print("R_h shape:", R_h.shape)
# Normalize? The blur kernel sums to 1, so its autocorrelation sum is 1.
print("R_h sum:", R_h.sum())

# Spatial autocorrelation after blur: R_b_spatial = R_spatial * R_h (convolution)
# We'll compute on a grid large enough to hold the result, then downsample to needed lags.
# We need the cross-covariance between x_y and x_p at specific lags.
# Let's compute everything on a grid of size N+20? Actually, we can just compute the convolution via FFT.
# We'll compute the power spectrum of blurred x_p: S_b = S * |H2|^2, where H2 is 2D blur frequency response.
H1 = np.fft.fft(h, n=N)  # 1D
H2 = np.outer(H1, H1)  # 2D
S_b = S * np.abs(H2)**2
R_b_spatial = np.fft.ifft2(S_b).real
R_b_spatial = np.fft.fftshift(R_b_spatial)
print("R_b_spatial[0,0] (variance after blur):", R_b_spatial[N//2, N//2])

# Cross-spectrum between x_p and blurred x_p: S_cross = S * H2 (since blur is symmetric, H2 is real? H2 is complex but symmetric blur gives real? Actually blur is symmetric, so H1 is real? cam_blur is symmetric, so H1 is real. So H2 is real.)
# S_cross = S * H2 (since x_b = blur(x_p), cross-spectrum = S * H2)
S_cross = S * H2.real  # H2 is real
R_cross = np.fft.ifft2(S_cross).real
R_cross = np.fft.fftshift(R_cross)
print("R_cross[0,0]:", R_cross[N//2, N//2])

# Now we need to build the 45x45 covariance matrix for a patch of x_y and cross-covariance with x_p patch.
# The patch is 3 channels, 3x5 spatial.
# For a given output position, the input patch indices: c in 0..2, h in 0..2, w in 0..4.
# We need the covariance between two such elements.
# Because of stationarity, the covariance depends on the channel pair and spatial offset (dh, dw).
# The spatial offset between two elements in the patch is (h1-h2, w1-w2).
# So we can precompute the needed spatial covariance matrices for lags from -2 to 2 in h and -4 to 4 in w.
# For each lag (dh, dw), we have a 3x3 matrix of channel covariances.

# Let's define a function to extract the 3x3 channel covariance for a given spatial lag from the full covariance model.
# For x_p: Σ_p[dy, dx] = C_xp * R_spatial[dy, dx]  (elementwise? Actually, Kronecker: for channels c1,c2, cov = C_xp[c1,c2] * R_spatial[dy,dx]).
# For x_y: Σ_y[dy, dx] = (Γ G M) C_xp (Γ G M)^T * R_b_spatial[dy, dx] + diag(var_n) * δ[dy,dx] (where δ is 1 at (0,0) else 0).
# For cross Σ_{x_y, x_p}[dy, dx] = (Γ G M) C_xp * R_cross[dy, dx] (since x_p and x_y have channels: x_y = J0 x_b + n, and x_b = blur(x_p). So cross-cov between x_y and x_p = J0 * cross-cov(x_b, x_p) = J0 * C_xp * R_cross[dy,dx]? Wait, careful with color matrices.

# Let's do it step by step with matrix multiplications for the channel part.
# Model: 
# x_p is a 3-channel image. For each pixel, the 3-vector has covariance C_xp.
# Spatial correlation is R_spatial.
# So E[ x_p(c1, i, j) x_p(c2, i+dy, j+dx) ] = C_xp[c1,c2] * R_spatial[dy, dx].
# 
# x_b = blur(x_p). Since blur is linear and channel-wise,
# E[ x_b(c1, i, j) x_b(c2, i+dy, j+dx) ] = C_xp[c1,c2] * R_b_spatial[dy, dx].
# 
# x_u = G M x_b. So x_u = A x_b where A = G M.
# E[ x_u(c1) x_u(c2) ] = (A C_xp A^T)[c1,c2] * R_b_spatial.
# 
# x_y = Γ x_u + n. So
# E[ x_y(c1) x_y(c2) ] = (Γ A C_xp A^T Γ)[c1,c2] * R_b_spatial + δ_{c1,c2} * var_n[c1] * δ[dy,dx].
# 
# Cross E[ x_y(c1) x_p(c2) ] = E[ (Γ A x_b(c1) + n) x_p(c2) ] = Γ A * E[ x_b(c1) x_p(c2) ] = (Γ A C_xp)[c1,c2] * R_cross[dy, dx].
# Because x_b and x_p are related: x_b = blur(x_p), so cross-cov = C_xp * R_cross.

A = G * M  # 3x3
C_u = A @ C_xp @ A.T  # color cov of x_u
C_y = Gamma @ C_u @ Gamma.T  # color cov of x_y (without noise)
C_cross = Gamma @ A @ C_xp  # cross color cov between x_y and x_p

print("C_y:\n", C_y)
print("C_cross:\n", C_cross)

# Now we can build the 45x45 matrices.
# The patch has 3 channels * 3 height * 5 width = 45 elements.
# We'll flatten in order: for c in 0..2, for h in 0..2, for w in 0..4.
# For two elements with indices (c1, h1, w1) and (c2, h2, w2), the covariance is:
# If x_y: cov = C_y[c1,c2] * R_b_spatial[h1-h2, w1-w2] + (if same pixel and c1==c2) var_n[c1] * δ_{h1,h2}δ_{w1,w2}
# For cross: cov = C_cross[c1,c2] * R_cross[h1-h2, w1-w2].

# We need to extract these values from the precomputed R arrays.
# R_spatial, R_b_spatial, R_cross are N x N arrays with zero lag at center (N//2, N//2).
# We'll need to access R[dy, dx] for dy in [-2,2], dx in [-4,4].
center = N // 2

def get_R(R, dy, dx):
    return R[center + dy, center + dx]

# Build the 45x45 covariance matrix for x_y patch
K = 45
Sigma_yy = np.zeros((K, K))
Sigma_yp = np.zeros((K, K))  # cross

# Precompute index mapping
idx = 0
indices = []
for c in range(3):
    for h in range(3):
        for w in range(5):
            indices.append((c, h, w))

for i in range(K):
    c1, h1, w1 = indices[i]
    for j in range(K):
        c2, h2, w2 = indices[j]
        dh = h1 - h2
        dw = w1 - w2
        R_b_val = get_R(R_b_spatial, dh, dw)
        R_cross_val = get_R(R_cross, dh, dw)
        Sigma_yy[i, j] = C_y[c1, c2] * R_b_val
        Sigma_yp[i, j] = C_cross[c1, c2] * R_cross_val
        if i == j and c1 == c2:
            Sigma_yy[i, j] += var_n[c1]  # noise variance added to diagonal

print("Sigma_yy condition number:", np.linalg.cond(Sigma_yy))
print("Sigma_yy max:", Sigma_yy.max(), "min:", Sigma_yy.min())

# Now for each output channel of conv1, we have old weights w_old of shape (3,3,5) -> 45.
old_conv1_w = W['conv1_w']  # (32, 3, 3, 5)
old_conv1_b = W['conv1_b']  # (32,)

# Solve for new weights: w_new = Sigma_yy^{-1} @ Sigma_yp @ w_old
# Since Sigma_yy and Sigma_yp are the same for all output channels (because the input statistics are the same), we can precompute the matrix M_opt = Sigma_yy^{-1} @ Sigma_yp.
# Actually, for each output channel o, w_new[o] = M_opt @ w_old[o].
M_opt = np.linalg.solve(Sigma_yy, Sigma_yp)  # 45x45
print("M_opt shape:", M_opt.shape)

new_conv1_w = np.zeros_like(old_conv1_w)
for o in range(32):
    w_flat = old_conv1_w[o].reshape(-1)  # 45
    w_new_flat = M_opt @ w_flat
    new_conv1_w[o] = w_new_flat.reshape(3, 3, 5)

print("New conv1_w max abs:", np.max(np.abs(new_conv1_w)))
print("New conv1_w min abs:", np.min(np.abs(new_conv1_w)))

# Bias correction: we need E[x_y] to adjust bias.
# Under linear model, E[x_y] = 0, so b_new = b_old? But true mean is not zero due to gamma.
# We can compute the mean of x_y under the exact camera for our assumed x_p distribution.
# Let's generate a large sample of x_p from our model and apply the exact camera to estimate mean.
# This is allowed because we are not running the network.
np.random.seed(0)
N_samples = 2000
mean_y = np.zeros(3)
for _ in range(N_samples):
    # Generate x_p with spatial correlation: we can generate white noise and filter with S.
    # But easier: generate directly in frequency domain.
    # We'll generate a random 64x64 image with power spectrum S.
    # Since S is defined on 128x128, we can generate 128x128 and crop to 64x64? Actually, the image size is 64x64.
    # Let's generate on 64x64 grid.
    # We'll create a 64x64 white noise, FFT, multiply by sqrt(S_64), IFFT.
    # We need S_64 defined on 64x64.
    # Let's redefine S on 64x64 for this purpose.
    pass  # We'll do this in a separate step to keep this block focused.

# For now, just keep old bias (mean 0 assumption)
new_conv1_b = old_conv1_b.copy()

# Save candidate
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

np.savez('/work/candidate_opt_linear.npz', **candidate)
print("Saved candidate_opt_linear.npz")
