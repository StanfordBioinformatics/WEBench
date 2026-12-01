# WHY: Decompose cand_4_hs_480's EXECUTE error into sensor-noise vs deterministic blur+gamma components using Pass 10, and analyze 3D (U_bar, U_grad_y, U_grad_x) exact Hermite covariance and analytical conv1_b/conv2 optimization.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval
import time

# 1. Decompose Pass 6 (noisy) vs Pass 10 (nonoise) vs Pass 1 (ref)
ref = np.load('/work/pass_1.npz')['source__outputs']
noisy = np.load('/work/pass_6.npz')['cand_4_hs_480__outputs']
nonoise = np.load('/work/pass_10.npz')['cand_4_hs_480__outputs']

ref_c = ref - ref.mean(axis=1, keepdims=True)
noisy_c = noisy - noisy.mean(axis=1, keepdims=True)
nonoise_c = nonoise - nonoise.mean(axis=1, keepdims=True)

rmse_tot = np.sqrt(np.mean((noisy_c - ref_c)**2))
rmse_det = np.sqrt(np.mean((nonoise_c - ref_c)**2))
rmse_nse = np.sqrt(np.mean((noisy_c - nonoise_c)**2))
corr_det = np.corrcoef(nonoise_c.ravel(), ref_c.ravel())[0, 1]
corr_tot = np.corrcoef(noisy_c.ravel(), ref_c.ravel())[0, 1]

print("=== 1. EXACT ERROR DECOMPOSITION OF cand_4_hs_480 (Passes 1, 6, 10) ===")
print(f"Total centered RMSE (noisy vs ref):        {rmse_tot:.4f} (Corr={corr_tot:.4f}, Top1={np.sum(np.argmax(noisy,1)==np.argmax(ref,1))}/16)")
print(f"Deterministic RMSE  (nonoise vs ref):      {rmse_det:.4f} (Corr={corr_det:.4f}, Top1={np.sum(np.argmax(nonoise,1)==np.argmax(ref,1))}/16)")
print(f"Pure noise RMSE     (noisy vs nonoise):    {rmse_nse:.4f} (variance frac = {(rmse_nse/rmse_tot)**2:.1%})")
print(f"Cross-term check: sqrt(det^2 + nse^2) =    {np.sqrt(rmse_det**2 + rmse_nse**2):.4f}")

breeds = ['Aby','Bas','Bom','Box','Bri','Kee','Per','Pug','StB','Sam','Sia','Sph']
ms_noisy = np.mean(noisy_c - ref_c, axis=0)
ms_nonse = np.mean(nonoise_c - ref_c, axis=0)
ms_diff  = np.mean(noisy_c - nonoise_c, axis=0)
print("\nPer-class mean shift:")
print("  Breed     | " + " ".join(f"{b:>5s}" for b in breeds))
print("  Noisy-Ref | " + " ".join(f"{v:+5.2f}" for v in ms_noisy))
print("  NoNse-Ref | " + " ".join(f"{v:+5.2f}" for v in ms_nonse))
print("  Noisy-NoN | " + " ".join(f"{v:+5.2f}" for v in ms_diff))
print(f"Scale(std_ratio): noisy={np.std(noisy_c)/np.std(ref_c):.4f}, nonoise={np.std(nonoise_c)/np.std(ref_c):.4f}")

# 2. Check 3D (U_bar, U_grad_y, U_grad_x) exact Hermite covariance!
t0 = time.time()
c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']
w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x
W_src = c1w.reshape(32, 45).T
W2_src = c2w.reshape(64, 480)

N = 128
y = np.fft.fftfreq(N) * N; x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij'); dist = np.sqrt(Y**2 + X**2)
fy = np.fft.fftfreq(N) * 2 * np.pi; fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij'); k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
c_arr = np.array([c for c, _, _ in coords])
y_arr = np.array([dy for _, dy, _ in coords])
x_arr = np.array([dx for _, _, dx in coords])
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]

# Check 3D orthogonal basis (U_bar, U_grad_y, U_grad_x) capture of m=2 at L=18 and L=12!
for L_chk in [12.0, 18.0]:
    R_s = np.exp(-dist / L_chk); S_s = np.real(np.fft.fft2(R_s))
    R_bb = np.real(np.fft.ifft2((H**2) * S_s))
    C_u1_15 = np.array([[R_bb[(2*(ky1-ky2))%N, (2*(kx1-kx2))%N] / R_bb[0, 0]
                         for (ky2, kx2) in grid_pos] for (ky1, kx1) in grid_pos])
    w1 = np.ones(15)
    w2 = np.array([ky for (ky, kx) in grid_pos], dtype=np.float64)
    w3 = np.array([kx for (ky, kx) in grid_pos], dtype=np.float64)
    w1 /= np.sqrt(w1 @ C_u1_15 @ w1)
    w2 /= np.sqrt(w2 @ C_u1_15 @ w2)
    w3 /= np.sqrt(w3 @ C_u1_15 @ w3)
    # Check orthogonality!
    print(f"\n3D basis check at L={L_chk:.0f}: orth=[{w1@C_u1_15@w2:.2e}, {w1@C_u1_15@w3:.2e}, {w2@C_u1_15@w3:.2e}]")
    for p_idx in [7, 1, 0]: # (0,0), (-2,0), (-2,-1)
        r1 = (C_u1_15 @ w1)[p_idx]
        r2 = (C_u1_15 @ w2)[p_idx]
        r3 = (C_u1_15 @ w3)[p_idx]
        r2_tot = r1**2 + r2**2 + r3**2
        print(f"  pos {grid_pos[p_idx]}: 3D r^2={r2_tot:.4f}, fraction of m=2 captured (r^4)={r2_tot**2:.4f}")
