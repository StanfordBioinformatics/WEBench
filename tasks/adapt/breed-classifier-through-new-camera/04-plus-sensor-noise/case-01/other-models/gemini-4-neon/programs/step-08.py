# WHY: Use folded BatchNorm weight structure of conv1_w and conv1_b (weights only) to verify and refine the analytical natural-image covariance C_pp (spectral slope alpha, RGB correlations, and mean color offset).
import numpy as np

c1_w = W["conv1_w"]  # (32, 3, 3, 5)
c1_b = W["conv1_b"]  # (32,)
W1 = c1_w.reshape(32, 45)

# 1. Check if conv1_b correlates with RGB spatial sums of conv1_w:
#    b_k = beta_k - sum_{c,dy,dx} w_k(c,dy,dx) * mu_c  =>  b_k ~ - W_dc @ mu_train
W_dc = c1_w.sum(axis=(2, 3))  # (32, 3)
# Least-squares check: b ≈ beta0 - W_dc @ mu_est
X_dc = np.column_stack([np.ones(32), -W_dc])
coef, _, _, _ = np.linalg.lstsq(X_dc, c1_b, rcond=None)
b_pred = X_dc @ coef
r2_dc = 1.0 - np.sum((c1_b - b_pred)**2) / np.sum((c1_b - c1_b.mean())**2)
print("=== 1. CONV1_B vs RGB DC SUMS (CHECK TRAINING MEAN COLOR) ===")
print(f"beta0 = {coef[0]:+.4f}, inferred mu_x_p = {np.round(coef[1:], 4)} "
      f"(in [0,1]: {np.round(0.5 + 0.25*coef[1:], 4)}), R^2 = {r2_dc:.4f}")
for c, cn in enumerate(["R", "G", "B"]):
    corr_c = np.corrcoef(W_dc[:, c], c1_b)[0, 1]
    print(f"  Corr(W_dc[{cn}], conv1_b) = {corr_c:+.4f}")

# 2. Check sigma_k = sqrt(w_k^T C_pp w_k) across all 32 filters for varying (alpha, rho_rgb)!
M = 128
fy = np.fft.fftfreq(M); fx = np.fft.fftfreq(M)
FY, FX = np.meshgrid(fy, fx, indexing="ij")
F2 = FY**2 + FX**2
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]

# Also separate filters into DC-heavy, Lum-heavy, High-freq to see balance!
C_basis = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], dtype=float)
C_basis /= np.linalg.norm(C_basis, axis=1, keepdims=True)
dc_frac = np.array([np.sum(np.broadcast_to(c1_w[i].mean(axis=(1,2), keepdims=True), (3,3,5))**2)/np.sum(c1_w[i]**2) for i in range(32)])
lum_frac = np.array([np.sum(np.einsum("ab,bhw->ahw", C_basis, c1_w[i])[0]**2)/np.sum(c1_w[i]**2) for i in range(32)])
w_norms = np.linalg.norm(W1, axis=1)

print("\n=== 2. FOLDED-BN EQUALIZATION TEST: CV(log sigma_k) ACROSS (alpha, rho_rgb, f0) ===")
# Under white noise (C_pp = I):
log_std_white = np.std(np.log(w_norms))
print(f"White (I):       std(log sig)={log_std_white:.4f} | sig range=[{w_norms.min():.3f}, {w_norms.max():.3f}] | "
      f"corr(log sig, DC)={np.corrcoef(np.log(w_norms), dc_frac)[0,1]:+.3f}, "
      f"corr(log sig, Lum)={np.corrcoef(np.log(w_norms), lum_frac)[0,1]:+.3f}")

best = (1e9, None)
for alpha in [1.4, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0]:
    for f0 in [1/64, 1/32, 1/16]:
        S = (F2 + f0**2) ** (-alpha / 2.0)
        S /= np.mean(S)
        r = np.real(np.fft.ifft2(S))
        R_sp = np.array([[r[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
        for rho_c in [0.0, 0.5, 0.75, 0.85, 0.90, 0.93]:
            R_rgb = np.array([[1.0, rho_c, rho_c*0.92],
                              [rho_c, 1.0, rho_c*1.02 if rho_c*1.02 < 0.99 else 0.98],
                              [rho_c*0.92, rho_c*1.02 if rho_c*1.02 < 0.99 else 0.98, 1.0]])
            C_pp = np.kron(R_rgb, R_sp)
            sigs = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp, W1))
            ls = np.std(np.log(sigs))
            if ls < best[0]:
                best = (ls, (alpha, f0, rho_c, sigs, r[0, 1]))

ls, (ba, bf0, brho, bsigs, br1) = best
print(f"\nBest simple isotropic 1/f^a model: alpha={ba}, f0={bf0:.4f}, rho_rgb={brho}, lag1={br1:.4f}")
print(f"  std(log sig)={ls:.4f} (down from {log_std_white:.4f}!!)")
print(f"  sig mean={bsigs.mean():.3f}, med={np.median(bsigs):.3f}, range=[{bsigs.min():.3f}, {bsigs.max():.3f}]")
print(f"  corr(log sig, DC)={np.corrcoef(np.log(bsigs), dc_frac)[0,1]:+.3f}, "
      f"corr(log sig, Lum)={np.corrcoef(np.log(bsigs), lum_frac)[0,1]:+.3f}")

# Print grid over alpha and rho_rgb at f0=1/32
print("\nGrid of std(log sig) at f0=1/32 (rows=alpha, cols=rho_rgb):")
rhos = [0.0, 0.5, 0.75, 0.85, 0.90, 0.93]
print("alpha \\ rho | " + " ".join(f"{r:6.2f}" for r in rhos))
for alpha in [1.4, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0]:
    S = (F2 + (1/32)**2) ** (-alpha / 2.0); S /= np.mean(S)
    r = np.real(np.fft.ifft2(S))
    R_sp = np.array([[r[(y1-y2)%M, (x1-x2)%M] for (y2,x2) in pts35] for (y1,x1) in pts35])
    vals = []
    for rho_c in rhos:
        R_rgb = np.array([[1.0, rho_c, rho_c*0.92],
                          [rho_c, 1.0, min(rho_c*1.02, 0.98)],
                          [rho_c*0.92, min(rho_c*1.02, 0.98), 1.0]])
        C_pp = np.kron(R_rgb, R_sp)
        sigs = np.sqrt(np.einsum("ij,jk,ik->i", W1, C_pp, W1))
        vals.append(np.std(np.log(sigs)))
    print(f"  {alpha:5.1f}     | " + " ".join(f"{v:6.4f}" for v in vals))

# 3. Also check if RGB channel variances (std_R, std_G, std_B) or H vs W anisotropy show up in conv1_w!
print("\n=== 3. CHECK ANISOTROPY & PER-CHANNEL SCALE IN CONV1_W ===")
# Compute mean squared weight per RGB channel and per spatial direction
for c, cn in enumerate(["R", "G", "B"]):
    print(f"  conv1_w channel {cn} Frobenius norm: {np.linalg.norm(c1_w[:, c]):.4f}")
# Compute H-gradient vs W-gradient norm in conv1_w
dh = np.linalg.norm(c1_w[:, :, 1:, :] - c1_w[:, :, :-1, :]) / np.sqrt(2*5)
dw = np.linalg.norm(c1_w[:, :, :, 1:] - c1_w[:, :, :, :-1]) / np.sqrt(3*4)
print(f"  conv1_w avg finite-diff norm: dH={dh:.4f}, dW={dw:.4f} (ratio dH/dW={dh/dw:.4f})")

# 4. Inspect best-model sig_k per channel!
print("\nPer-channel sigma_k under best C_pp (with var=1):")
for i in range(32):
    print(f"  ch {i:2d}: ||w||={w_norms[i]:.3f} -> sig_k={bsigs[i]:.3f} (b={c1_b[i]:+.3f}, DC={dc_frac[i]:.2f}, Lum={lum_frac[i]:.2f})")
