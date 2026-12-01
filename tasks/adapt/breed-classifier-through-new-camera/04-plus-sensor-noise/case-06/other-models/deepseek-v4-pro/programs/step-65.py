# WHY: Derive optimal M and g by minimizing expected MSE between x_p and M(g*x_y) under a natural-image spectral model.
# This is analytic, no network run.
import numpy as np
from scipy.optimize import minimize
from scipy.signal import convolve2d

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur  # length 11
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# Linear forward model parameters
C = np.diag(cam_gamma) @ (cam_gain * cam_mix)  # 3x3
# Noise variance in x_y (standardized)
# At u=0.5, noise_std_u = sqrt(noise0^2 + noise1^2*0.5)
noise_var_u = noise0**2 + noise1**2 * 0.5
noise_std_y = cam_gamma * np.sqrt(noise_var_u)  # per channel
noise_std_x_y = 4.0 * noise_std_y  # standardized
Sigma_noise = np.diag(noise_std_x_y**2)
print("C:\n", C)
print("Sigma_noise:", np.diag(Sigma_noise))

# Assume signal statistics: x_p has power spectrum S(f) = 1/(f^2 + f0^2)
f0 = 0.05  # low-frequency cutoff
# Assume color covariance Sigma_p (from typical natural images)
# We can use identity for simplicity, or estimate from source? We'll use identity scaled.
# The variance of x_p is about 1.33 (from uniform distribution). We'll set Sigma_p = var_x * I.
var_x = 1.33
Sigma_p = var_x * np.eye(3)

# Discretize frequency axis (64 points for 64x64 image)
N = 64
freqs = np.fft.fftfreq(N)  # from -0.5 to 0.5
df = 1.0 / N
# We'll integrate over [0, 0.5] due to symmetry, and double for negative frequencies.

# Frequency response of h
H_1d = np.fft.fft(h, n=N)  # length N, complex
# For real symmetric h, H_1d is real.
H_1d = np.abs(H_1d)  # magnitude (should be real, but just in case)

# Power spectrum S(f) for positive frequencies
S = 1.0 / (freqs[:N//2+1]**2 + f0**2)
S = np.maximum(S, 0)  # avoid negative at DC? freq=0 gives 1/f0^2.

# 2D power spectrum separable: S_2d(fx, fy) = S(fx) * S(fy)
# H_2d(fx, fy) = H_1d(fx) * H_1d(fy)

# Function to compute MSE given g (11 taps symmetric) and M (3x3)
def compute_mse(g_params, M_flat=None):
    # g_params: 6 parameters for symmetric g (center, pairs)
    g = np.zeros(11)
    g[5] = g_params[0]
    g[4] = g[6] = g_params[1]
    g[3] = g[7] = g_params[2]
    g[2] = g[8] = g_params[3]
    g[1] = g[9] = g_params[4]
    g[0] = g[10] = g_params[5]
    # Frequency response of g
    G_1d = np.fft.fft(g, n=N)
    G_1d = np.abs(G_1d)  # real
    
    # If M_flat is None, we'll optimize M later, but for now assume given.
    # We'll compute optimal M given g analytically inside.
    # We'll do a two-step: given g, solve for optimal M.
    # Then return MSE with that M.
    # To do that, we need to integrate over 2D frequencies.
    # We'll approximate the integral by summing over discrete frequencies.
    # For each (fx, fy), compute the transfer functions.
    # Since everything is separable, we can simplify: H(fx,fy)=Hx*Hy, G(fx,fy)=Gx*Gy.
    # The MSE expression involves integrals of products.
    # We'll compute the necessary matrices by numerical integration.
    
    # We'll compute the following integrals (over fx, fy in [0,0.5] with appropriate weights):
    # A = ∫ S(fx,fy) |H(fx,fy)|^2 dfx dfy
    # B = ∫ S(fx,fy) H(fx,fy)* G(fx,fy) dfx dfy   (complex? H and G are real, so just product)
    # D = ∫ S(fx,fy) |G(fx,fy)|^2 dfx dfy
    # Also need noise term: E = ∫ |G(fx,fy)|^2 dfx dfy
    # Since Sigma_noise is constant over frequency.
    
    # We'll integrate over the full 2D grid.
    # Build 2D arrays for S, H, G on the full NxN grid.
    fx = np.fft.fftfreq(N).reshape(1, -1)
    fy = np.fft.fftfreq(N).reshape(-1, 1)
    S_fx = 1.0 / (fx**2 + f0**2)
    S_fy = 1.0 / (fy**2 + f0**2)
    S_2d = S_fy * S_fx  # (N, N)
    H_2d = np.abs(np.fft.fft(h, n=N).reshape(-1, 1)) * np.abs(np.fft.fft(h, n=N).reshape(1, -1))
    G_2d = np.abs(np.fft.fft(g, n=N).reshape(-1, 1)) * np.abs(np.fft.fft(g, n=N).reshape(1, -1))
    
    # Compute scalar integrals (multiplied by df^2, but df = 1/N)
    df = 1.0 / N
    # integral of S * H^2
    A_val = np.sum(S_2d * H_2d**2) * df**2
    # integral of S * H * G
    B_val = np.sum(S_2d * H_2d * G_2d) * df**2
    # integral of S * G^2
    D_val = np.sum(S_2d * G_2d**2) * df**2
    # integral of G^2 (noise)
    E_val = np.sum(G_2d**2) * df**2
    
    # Now, the expected MSE for a given M is:
    # MSE = tr( Sigma_p ) - 2 * tr( M C Sigma_p B_val? Wait, careful.
    # The formula:
    # x_p_est = M (g * x_y) = M G (C H x_p + n)
    # Error = x_p - M G C H x_p - M G n
    # Covariance of error = Sigma_p - M G C H Sigma_p - Sigma_p H* C* G* M* + M G C H Sigma_p H* C* G* M* + M G Sigma_n G* M*
    # Taking expectation over frequency: the cross-spectra involve S(f).
    # Since the spatial and color covariances are separable, the integrals factor.
    # Let's define the scalar integrals:
    # I1 = ∫ S(f) |H(f)|^2 df  (already A_val? Wait, A_val is ∫ S |H|^2, but that's for 2D. Since S_2d = S(fx)S(fy), H_2d = H(fx)H(fy), then A_val = (∫ S(f) H(f)^2 df)^2? Actually, separable: ∫ S(fx)S(fy) H(fx)^2 H(fy)^2 dfx dfy = (∫ S(f) H(f)^2 df)^2. So we can compute 1D integrals and square them. But we also have cross terms? The MSE expression involves terms like ∫ S(fx,fy) H(fx,fy) G(fx,fy) dfx dfy. Since all are separable, the 2D integral is the product of 1D integrals. So we can compute 1D integrals and use them. That's simpler and more accurate.
    
    # Let's compute 1D integrals over positive frequencies [0, 0.5] with df, and multiply by 2 for negative? Actually, the total integral over full frequency range is what matters. For real symmetric signals, the integral from -0.5 to 0.5 is twice the integral from 0 to 0.5. But since we'll use consistent normalization, the ratios will be correct.
    # We'll compute the 1D integrals over the full N points (which includes both positive and negative). The sum * df approximates the integral over [-0.5, 0.5].
    # Let's compute:
    # I_SH2 = ∫ S(f) H(f)^2 df
    # I_SH = ∫ S(f) H(f) df   (wait, we need ∫ S(f) H(f) G(f) df)
    # I_SG2 = ∫ S(f) G(f)^2 df
    # I_G2 = ∫ G(f)^2 df
    # Since H and G are symmetric, their FFTs are real. So we can just use the magnitude.
    
    # We'll use the full frequency vector (length N).
    S_full = 1.0 / (freqs**2 + f0**2)
    H_full = np.abs(np.fft.fft(h, n=N))
    G_full = np.abs(np.fft.fft(g, n=N))
    
    I_SH2_1d = np.sum(S_full * H_full**2) * df
    I_SHG_1d = np.sum(S_full * H_full * G_full) * df
    I_SG2_1d = np.sum(S_full * G_full**2) * df
    I_G2_1d = np.sum(G_full**2) * df
    
    # The 2D integrals are squares of 1D integrals because of separability:
    I_SH2 = I_SH2_1d**2
    I_SHG = I_SHG_1d**2
    I_SG2 = I_SG2_1d**2
    I_G2 = I_G2_1d**2
    
    # Now, the MSE matrix (3x3) for the error:
    # Let K = M @ C
    # MSE_matrix = Sigma_p - I_SHG * (K @ Sigma_p + Sigma_p @ K.T) + I_SG2 * (K @ Sigma_p @ K.T) + I_G2 * (M @ Sigma_noise @ M.T)
    # But careful: the term E[x_p x_p^T] = Sigma_p (the total variance, integrated over frequency). Actually, the total variance of x_p is ∫ S_2d(f) df * Sigma_p = (∫ S(f) df)^2 * Sigma_p.
    I_S = np.sum(S_full) * df
    I_S2 = I_S**2  # total power of x_p
    Sigma_p_total = I_S2 * Sigma_p  # This is the total covariance matrix of x_p.
    
    # The cross term: E[x_p (x_p_est)^T] = M @ C @ E[(h*x_p) (h*x_p)^T] ? Actually, x_p_est = M G (C H x_p + n). So E[x_p x_p_est^T] = M G C H E[x_p x_p^T] (since noise uncorrelated). E[x_p x_p^T] has power spectrum S(f) * Sigma_p. So the integral gives I_SHG * Sigma_p? Wait, the spatial part: E[x_p (h*x_p)] has spectrum S(f) H(f). And then multiplied by G. So overall: I_SHG * Sigma_p. So the cross-covariance is I_SHG * (Sigma_p @ (M @ C).T)? Let's derive properly.
    
    # Let's write the error covariance matrix (3x3) for the spatial average (i.e., the total MSE over all pixels). We can treat the signals as vectors of length 3 per pixel. The total MSE is E[ ||x_p - M(g*x_y)||^2 ] = tr(E[ (x_p - M(g*x_y)) (x_p - M(g*x_y))^T ]) integrated over space.
    # Because of stationarity, the spatial average equals the expectation at a single pixel. So we can compute the MSE for a single pixel.
    # The pixel value x_p is a random vector with covariance Sigma_p_total? Actually, the pixel variance is not I_S2 * Sigma_p; I_S2 is the integrated power over all frequencies, which equals the variance of the pixel if the signal is white? No. The power spectrum S(f) defines the variance of each frequency component. The total variance of the pixel is ∫ S(f) df * Sigma_p? Actually, for a stationary process, the covariance of a pixel is the integral of the power spectrum over all frequencies. So the pixel covariance is (∫ S(f) df) * Sigma_p = I_S * Sigma_p? Wait, the power spectrum S(f) is defined such that the variance of the process is ∫ S(f) df. For a 2D process, the pixel variance is ∫ S(fx, fy) dfx dfy = (∫ S(f) df)^2. So the pixel variance is I_S^2 * Sigma_p. That's I_S2. So Sigma_p_total is the pixel covariance. Good.
    
    # Now, the estimate x_p_est = M (g * x_y). Since g is a spatial filter, the pixel value of g * x_y is a linear combination of neighboring x_y. The covariance of x_p_est at a pixel involves the power spectrum of x_y and the filter G.
    # We can compute the covariance matrices:
    # Let A = M @ C (3x3 matrix).
    # Let r_hg = I_SHG / I_S2? Actually, the correlation between x_p and h*x_p is ∫ S(f) H(f) df / ∫ S(f) df. Let's define normalized correlation coefficients:
    # alpha = I_SHG_1d / I_S_1d? Not exactly.
    # Better: The cross-covariance matrix between x_p and x_p_est is:
    # Cov(x_p, x_p_est) = M @ C @ E[ (h*x_p) (g*h*x_p)^T ]? No, x_p_est = M (g * (C (h*x_p) + n)) = M C (g * h * x_p) + M (g * n).
    # So Cov(x_p, x_p_est) = M C Cov(x_p, g * h * x_p). Since g and h are filters, the covariance at the same pixel is the integral of S(f) H(f) G(f) df? Actually, (g * h * x_p) at a pixel is the convolution of x_p with filter (g*h). The cross-covariance between x_p at a pixel and the convolved signal at the same pixel is the integral of the cross-spectrum S(f) H(f) G(f) (since convolution). So the matrix is (I_SHG * Sigma_p) @ (M C)^T? Wait, the order: x_p is a vector, x_p_est = M C ( (g*h) * x_p ) + noise. So E[ x_p x_p_est^T ] = E[ x_p ( (g*h) * x_p )^T ] C^T M^T = (I_SHG * Sigma_p) @ (M C)^T? But Sigma_p is the color covariance. Actually, if x_p has color covariance Sigma_p and spatial correlation, the cross-covariance is I_SHG * Sigma_p (since color and space are separable). So Cov(x_p, x_p_est) = I_SHG * Sigma_p @ (M C)^T.
    
    # Similarly, Cov(x_p_est) = M C Cov((g*h)*x_p) C^T M^T + M Cov(g*n) M^T
    # Cov((g*h)*x_p) at a pixel is I_S(GH)2 * Sigma_p, where I_S(GH)2 = (∫ S(f) G(f) H(f) df)^2? Actually, the variance of the convolved signal is ∫ S(f) |G(f)H(f)|^2 df = I_SG2H2? Wait, we need I_SG2H2 = ∫ S(f) G(f)^2 H(f)^2 df. That's I_SG2H2_1d^2.
    # Cov(g*n): the noise is white with covariance Sigma_noise. After filter g, the covariance at a pixel is (∫ G(f)^2 df)^2 * Sigma_noise = I_G2 * Sigma_noise.
    
    # So the error covariance:
    # ErrCov = Sigma_p_total - 2 * I_SHG * Sym(Sigma_p @ (M C)^T) + I_SG2H2 * (M C) Sigma_p (M C)^T + I_G2 * M Sigma_noise M^T
    # where Sym(X) = (X + X^T)/2.
    # And MSE = trace(ErrCov).
    
    # Let's compute the necessary 1D integrals:
    I_S_1d = np.sum(S_full) * df
    I_SHG_1d = np.sum(S_full * H_full * G_full) * df
    I_SG2H2_1d = np.sum(S_full * G_full**2 * H_full**2) * df
    I_G2_1d = np.sum(G_full**2) * df
    
    I_S = I_S_1d**2
    I_SHG = I_SHG_1d**2
    I_SG2H2 = I_SG2H2_1d**2
    I_G2 = I_G2_1d**2
    
    Sigma_p_total = I_S * Sigma_p
    
    # Now, given g, we can find the optimal M by minimizing MSE = tr(ErrCov).
    # This is a quadratic function of M. We can solve for M in closed form.
    # Let K = M @ C. Then ErrCov = Sigma_p_total - 2 I_SHG * Sym(Sigma_p @ K.T) + I_SG2H2 * K Sigma_p K.T + I_G2 * K C^{-1} Sigma_noise (C^{-1})^T K^T? Wait, M = K @ C^{-1}. So M Sigma_noise M^T = K @ C^{-1} Sigma_noise (C^{-1})^T @ K^T.
    # Let S_noise_tilde = C^{-1} Sigma_noise (C^{-1})^T.
    # Then ErrCov = Sigma_p_total - 2 I_SHG * Sym(Sigma_p @ K.T) + I_SG2H2 * K Sigma_p K.T + I_G2 * K S_noise_tilde K^T.
    # = Sigma_p_total - I_SHG (Sigma_p K^T + K Sigma_p) + K ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde ) K^T.
    # This is a standard form. The optimal K is found by setting derivative to zero:
    # - I_SHG Sigma_p + ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde ) K^T = 0? Let's derive carefully.
    # Trace derivative: d/dK tr(K A K^T) = 2 K A. d/dK tr(Sigma_p K^T) = Sigma_p.
    # So derivative of MSE w.r.t K:
    # -2 I_SHG Sigma_p + 2 K ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde ) = 0.
    # Thus K^T = I_SHG * ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde )^{-1} Sigma_p.
    # Wait, K is on the left: the term is K (something) K^T, so derivative gives 2 K (something). So:
    # 2 K ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde ) - 2 I_SHG Sigma_p = 0
    # => K ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde ) = I_SHG Sigma_p
    # => K = I_SHG Sigma_p @ inv( I_SG2H2 Sigma_p + I_G2 S_noise_tilde )
    # Then M = K @ C^{-1}.
    
    # Note: The matrices are 3x3.
    A_mat = I_SG2H2 * Sigma_p + I_G2 * S_noise_tilde
    # Solve K A = I_SHG Sigma_p => K = I_SHG * Sigma_p @ np.linalg.inv(A_mat)
    K_opt = I_SHG * Sigma_p @ np.linalg.inv(A_mat)
    M_opt = K_opt @ np.linalg.inv(C)
    
    # Compute the resulting MSE
    ErrCov = Sigma_p_total - 2 * I_SHG * (Sigma_p @ K_opt.T)  # Actually Sym part, but since K_opt is such that equation holds, it will be symmetric? We'll just compute directly.
    # Actually, Sym(Sigma_p @ K.T) = (Sigma_p @ K.T + K @ Sigma_p) / 2. But since K satisfies the equation, the derivative is zero, so the MSE is:
    MSE_val = np.trace(Sigma_p_total - K_opt @ ( I_SG2H2 Sigma_p + I_G2 S_noise_tilde ) @ K_opt.T)
    # Let's compute explicitly to be safe:
    ErrCov = Sigma_p_total - I_SHG * (Sigma_p @ K_opt.T + K_opt @ Sigma_p) + K_opt @ A_mat @ K_opt.T
    MSE_val = np.trace(ErrCov)
    return MSE_val, M_opt, g

# Precompute C_inv and S_noise_tilde
C_inv = np.linalg.inv(C)
S_noise_tilde = C_inv @ Sigma_noise @ C_inv.T

# Objective function for g (params 6)
def objective(g_params):
    mse, _, _ = compute_mse(g_params)
    return mse

# Initial g: delta
init_g = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
res = minimize(objective, init_g, method='Nelder-Mead', options={'maxiter': 500, 'xatol': 1e-8, 'fatol': 1e-8})
print("Optimization result:", res.message, "MSE:", res.fun)
opt_g_params = res.x
opt_g = np.zeros(11)
opt_g[5] = opt_g_params[0]
opt_g[4] = opt_g[6] = opt_g_params[1]
opt_g[3] = opt_g[7] = opt_g_params[2]
opt_g[2] = opt_g[8] = opt_g_params[3]
opt_g[1] = opt_g[9] = opt_g_params[4]
opt_g[0] = opt_g[10] = opt_g_params[5]
_, M_opt, _ = compute_mse(opt_g_params)
print("Optimal g:", opt_g)
print("g sum:", opt_g.sum())
print("M_opt:\n", M_opt)

# Check g*h
gh = np.convolve(opt_g, h, mode='full')
print("(g*h) center:", gh[len(gh)//2])

# Now compute bias B for standardized space
# The linear estimate is x_p_est = M_opt (g * x_y). Since we didn't include a constant term, we need to check if zero mean input gives zero mean output.
# Under our linearized model, x_y has mean zero (since p=0.5 gives x_p=0, and linearization gives x_y=0). So no bias needed.
# However, the actual camera may have a non-zero mean due to non-linearity. We can compute the expected value of x_y under uniform p and include a bias term in the estimator: x_p_est = M (g * x_y) + b.
# The optimal b is mean(x_p) - M g * mean(x_y). Since mean(x_p)=0, if mean(x_y) != 0, b is non-zero.
# We can compute mean(x_y) analytically? Instead, we'll rely on the fact that the source network was trained with zero-mean inputs, and our linear inverse should preserve zero mean. The non-zero mean might be small. We'll omit bias for now and see performance.

# Absorb into conv1
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
G2 = np.outer(opt_g, opt_g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_opt[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

new_conv1_b = conv1_b.copy()  # no bias change
print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate_wiener_analytic
answer = {}
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
             'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
             'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    if name == 'conv1_w':
        answer[name] = new_conv1_w
    elif name == 'conv1_b':
        answer[name] = new_conv1_b
    else:
        answer[name] = W[name].copy()
np.savez('/work/candidate_wa.npz', **answer)
print("Saved candidate_wa.npz")
