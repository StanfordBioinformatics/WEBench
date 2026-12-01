# WHY: Compute the exact 3x5 finite-support spatio-chromatic Wiener filter vs infinite-support Wiener bound for each of the 32 conv1 filters using analytical natural-image covariance and exact camera physics, and inspect the spatial structure of conv1 filters.
import numpy as np

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
blur = W['cam_blur'] # (11,)
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

# Print a few conv1 filters (luminance average and R,G,B) to see what they look like
print("=== SAMPLE CONV1 FILTERS (mean over RGB, and R-G) ===")
for idx in [0, 25, 1, 23, 3, 5, 30, 4]:
    w = c1w[idx]
    print(f"Filter {idx} (||w||={np.linalg.norm(w):.3f}, b={c1b[idx]:+.3f}):")
    print("  mean(RGB):\n", np.round(w.mean(axis=0), 3))
    print("  R-G:\n", np.round(w[0] - w[1], 3))

# Now compute exact analytical spatio-chromatic covariance R_p(dy, dx, c1, c2) for natural images!
# In standardized space x_p = 4*(p - 0.5):
# Natural images have std(p) ~ 0.25 => var(x_p) ~ 1.0
# Spatial autocorrelation of natural images (64x64 photos):
# Use realistic isotropic 2D power spectrum on a large grid (128x128) to avoid wraparound,
# or exponential autocorrelation R_s(r) = exp(-r / L) or 1/(w0^2 + w^2)
# Let's test L = 8 px (i.e. adjacent pixel corr rho = exp(-1/8) = 0.882, typical for 64x64 natural images)
# AND also check sensitivity to L = 5 (rho=0.82) and L = 14 (rho=0.93) and power-law 1/(w0^2+w^2)!
def make_spatial_autocorr_grid(N=128, mode='powerlaw', param=2.0):
    fy = np.fft.fftfreq(N) * 2 * np.pi
    fx = np.fft.fftfreq(N) * 2 * np.pi
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    r2 = FY**2 + FX**2
    if mode == 'powerlaw':
        # S(w) = 1 / (w0^2 + r2)^(param/2), with w0 = 2*pi/64 (image scale)
        w0 = 2 * np.pi / 64.0
        S = 1.0 / (w0**2 + r2)**(param / 2.0)
    elif mode == 'exp':
        # Direct spatial exp(-r / param)
        y = np.fft.fftfreq(N) * N
        x = np.fft.fftfreq(N) * N
        Y, X = np.meshgrid(y, x, indexing='ij')
        R = np.exp(-np.sqrt(Y**2 + X**2) / param)
        return R, np.real(np.fft.fft2(R))
    S = S / np.mean(S) # so R(0,0) = 1.0
    R = np.real(np.fft.ifft2(S))
    return R, S

# Let's check adjacent-pixel correlation for different natural-image priors:
for name, mode, param in [('1/(w0^2+w^2) [alpha=2]', 'powerlaw', 2.0),
                          ('1/(w0^2+w^2)^1.2 [alpha=2.4]', 'powerlaw', 2.4),
                          ('exp(-r/8)', 'exp', 8.0),
                          ('exp(-r/12)', 'exp', 12.0)]:
    R, S = make_spatial_autocorr_grid(128, mode, param)
    print(f"Prior {name:28s}: R(0,0)={R[0,0]:.4f}, R(0,1)={R[0,1]:.4f}, R(0,2)={R[0,2]:.4f}, R(0,4)={R[0,4]:.4f}")

# Now build the EXACT 45x45 covariance matrices in x_v space (before gamma) AND compute Wiener filters!
N = 128
R_s, S_s = make_spatial_autocorr_grid(N, 'powerlaw', 2.0)
# Color covariance for natural photographs (in standardized x_p space, var=1):
# Luminance/chrominance decomposition: natural photos have ~0.85-0.90 RGB corr
C_rgb = np.array([[1.00, 0.88, 0.78],
                  [0.88, 1.00, 0.88],
                  [0.78, 0.88, 1.00]])

# Blur transfer function on N=128 grid
fy = np.fft.fftfreq(N) * 2 * np.pi
fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))

# Cross-correlation spatial functions:
# R_bp = blur * R_p -> FFT is H * S_s
# R_bb = blur * blur * R_p -> FFT is H^2 * S_s
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))

# Noise variance in x_v = 4*(v - 0.5):
# E[sigma_v^2] = noise[0]^2 + noise[1]^2 * 0.5
sigma_eta2 = 16.0 * (noise[0]**2 + noise[1]**2 * 0.5)
print(f"\nsigma_eta2 = {sigma_eta2:.6f} (std_eta = {np.sqrt(sigma_eta2):.4f})")

# Build 45x45 matrices for (c, iy, ix) with iy in [-1,0,1], ix in [-2,-1,0,1,2]
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
R_pp = np.zeros((45, 45))
R_vv = np.zeros((45, 45))
R_vp = np.zeros((45, 45))

C_uu = A @ C_rgb @ A.T
C_up = A @ C_rgb

for a, (c1, y1, x1) in enumerate(coords):
    for b, (c2, y2, x2) in enumerate(coords):
        dy = (y1 - y2) % N
        dx = (x1 - x2) % N
        R_pp[a, b] = C_rgb[c1, c2] * R_s[dy, dx]
        R_vv[a, b] = C_uu[c1, c2] * R_bb[dy, dx] + (sigma_eta2 if (a == b) else 0.0)
        R_vp[a, b] = C_up[c1, c2] * R_bp[dy, dx]

# Also compute the UNCONSTRAINED (infinite support) Wiener MSE in frequency domain!
# At each freq f:
# S_pp(f) = S_s(f) * C_rgb (3x3)
# S_vv(f) = S_s(f) * H(f)^2 * C_uu + sigma_eta2 * I_3
# S_vp(f) = S_s(f) * H(f) * C_up
# Optimal infinite-support filter for filter w(f) (3,):
# w_opt_inf(f) = S_vv(f)^{-1} S_vp(f) w(f)
# Achieved MSE = mean_f w(f)^H [S_pp(f) - S_vp(f)^H S_vv(f)^{-1} S_vp(f)] w(f)
W1_fft_128 = np.zeros((32, 3, N, N), dtype=complex)
for iy, dy in enumerate([-1, 0, 1]):
    for ix, dx in enumerate([-2, -1, 0, 1, 2]):
        W1_fft_128[:, :, dy % N, dx % N] = c1w[:, :, iy, ix]
W1_fft_128 = np.fft.fft2(W1_fft_128) # note: same power as conj

# Precompute posterior error covariance matrix in freq domain: E_inf(f) (N, N, 3, 3)
I3 = np.eye(3)
E_inf = np.zeros((N, N, 3, 3))
for iy in range(N):
    for ix in range(N):
        sf = S_s[iy, ix]
        hf = H[iy, ix]
        Svv = sf * (hf**2) * C_uu + sigma_eta2 * I3
        Svp = sf * hf * C_up
        Spp = sf * C_rgb
        E_inf[iy, ix] = Spp - Svp.T @ np.linalg.solve(Svv, Svp)

# Solve 45x45 Wiener for all 32 conv1 filters AND compare:
# (1) Color-only A_inv (no spatial deconv)
# (2) 3x5 finite-support Wiener (joint spatio-chromatic)
# (3) Infinite-support Wiener bound
print("\nch | std_src | relMSE_colorOnly | relMSE_3x5Wiener | relMSE_infWiener | corr_3x5 | corr_inf | ||w_tilde|| / ||w_colorOnly||")
tot_var = 0.0
tot_mse_col = 0.0
tot_mse_35 = 0.0
tot_mse_inf = 0.0

W1_wiener = np.zeros_like(c1w)
for i in range(32):
    w = c1w[i].reshape(45)
    var_src = w @ R_pp @ w
    # Color-only filter: w_col[d] = sum_c w[c] * A_inv[c, d]
    w_col = np.einsum('cij,cd->dij', c1w[i], A_inv).reshape(45)
    mse_col = var_src - 2 * (w_col @ R_vp @ w) + (w_col @ R_vv @ w)
    # 3x5 Wiener filter
    w_35 = np.linalg.solve(R_vv, R_vp @ w)
    W1_wiener[i] = w_35.reshape(3, 3, 5)
    mse_35 = var_src - w_35 @ (R_vp @ w)
    corr_35 = np.sqrt(max(0.0, 1.0 - mse_35 / var_src))
    # Infinite-support Wiener MSE
    Wf = W1_fft_128[i] # (3, N, N)
    mse_inf = np.real(np.mean(np.einsum('cij,ijcd,dij->ij', np.conj(Wf), E_inf, Wf)))
    corr_inf = np.sqrt(max(0.0, 1.0 - mse_inf / var_src))
    
    tot_var += var_src
    tot_mse_col += mse_col
    tot_mse_35 += mse_35
    tot_mse_inf += mse_inf
    print(f"{i:2d} | {np.sqrt(var_src):7.3f} | {np.sqrt(mse_col/var_src):16.3f} | {np.sqrt(mse_35/var_src):16.3f} | "
          f"{np.sqrt(mse_inf/var_src):16.3f} | {corr_35:8.4f} | {corr_inf:8.4f} | {np.linalg.norm(w_35)/np.linalg.norm(w_col):10.3f}")

print(f"\nOVERALL relRMSE (sqrt(tot_mse/tot_var)):")
print(f"  Color-only A_inv:  {np.sqrt(tot_mse_col/tot_var):.4f}")
print(f"  3x5 Wiener:        {np.sqrt(tot_mse_35/tot_var):.4f}")
print(f"  Inf-supp Wiener:   {np.sqrt(tot_mse_inf/tot_var):.4f}")
