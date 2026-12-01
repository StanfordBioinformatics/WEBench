# WHY: Compute corrected 3x5 Wiener vs color-only vs infinite-support Wiener errors across natural-image priors, compute the analytical truncated-normal operating distribution of camera channels u_c on each conv1 activation region {z_i > 0}, and inspect conv2..fc2 structure.
import numpy as np
from scipy.stats import norm

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

N = 128
fy = np.fft.fftfreq(N) * 2 * np.pi
fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))

# Realistic RGB covariance in standardized x_p = 4*(p-0.5) space (var ~ 1.0)
C_rgb = np.array([[1.00, 0.88, 0.78],
                  [0.88, 1.00, 0.88],
                  [0.78, 0.88, 1.00]])
sigma_eta2 = 16.0 * (noise[0]**2 + noise[1]**2 * 0.5)
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]

W1_fft_128 = np.zeros((32, 3, N, N), dtype=complex)
for iy, dy in enumerate([-1, 0, 1]):
    for ix, dx in enumerate([-2, -1, 0, 1, 2]):
        W1_fft_128[:, :, dy % N, dx % N] = c1w[:, :, iy, ix]
W1_fft_128 = np.fft.fft2(W1_fft_128)

def analyze_prior(name, R_s, S_s):
    R_bp = np.real(np.fft.ifft2(H * S_s))
    R_bb = np.real(np.fft.ifft2((H**2) * S_s))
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

    # Infinite-support Wiener error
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

    tot_var = tot_col = tot_35 = tot_inf = 0.0
    tot_col_only_blur = 0.0
    W_35 = np.zeros((32, 45))
    per_ch = []
    for i in range(32):
        w = c1w[i].reshape(45)
        var_src = w @ R_pp @ w
        w_col = np.einsum('cij,cd->dij', c1w[i], A_inv).reshape(45)
        mse_col = var_src - 2 * (w_col @ R_vp @ w) + (w_col @ R_vv @ w_col)
        w_35 = np.linalg.solve(R_vv, R_vp @ w)
        W_35[i] = w_35
        mse_35 = var_src - w_35 @ (R_vp @ w)
        Wf = W1_fft_128[i]
        mse_inf = np.real(np.mean(np.einsum('cij,ijcd,dij->ij', np.conj(Wf), E_inf, Wf)))
        tot_var += var_src
        tot_col += mse_col
        tot_35 += mse_35
        tot_inf += mse_inf
        per_ch.append((i, np.sqrt(var_src), np.sqrt(mse_col/var_src), np.sqrt(mse_35/var_src), np.sqrt(mse_inf/var_src)))
    print(f"Prior {name:24s}: relRMSE colorOnly={np.sqrt(tot_col/tot_var):.4f}, "
          f"3x5Wiener={np.sqrt(tot_35/tot_var):.4f}, infWiener={np.sqrt(tot_inf/tot_var):.4f}")
    return W_35, R_pp, R_vp, R_vv, per_ch

y = np.fft.fftfreq(N) * N
x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij')
dist = np.sqrt(Y**2 + X**2)

priors = {}
for L in [5.0, 8.0, 12.0, 18.0]:
    R_s = np.exp(-dist / L)
    S_s = np.real(np.fft.fft2(R_s))
    priors[f"exp(-r/{L:.0f})"] = analyze_prior(f"exp(-r/{L:.0f})", R_s, S_s)

# Also power-law alpha=2.5
w0 = 2 * np.pi / 64.0
S_pl = 1.0 / (w0**2 + FY**2 + FX**2)**1.25
S_pl = S_pl / np.mean(S_pl)
R_pl = np.real(np.fft.ifft2(S_pl))
priors["pl_2.5"] = analyze_prior("pl_2.5", R_pl, S_pl)

# Compare cosine similarity of W_35 across different priors!
print("\nCosine similarity of 3x5 Wiener weight tensor across priors:")
keys = list(priors.keys())
for k1 in keys:
    row = []
    v1 = priors[k1][0].ravel()
    for k2 in keys:
        v2 = priors[k2][0].ravel()
        row.append(f"{np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)):.4f}")
    print(f"  {k1:14s}: " + "  ".join(row))

# Print per-channel table for exp(-r/12)
W_35, R_pp, R_vp, R_vv, per_ch = priors["exp(-r/12)"]
print("\n=== PER-CHANNEL FOR exp(-r/12) + ANALYTICAL CONDITIONAL u_1 ON {z_i > 0} ===")
print("ch | std_src | relCol | rel3x5 | relInf | P(z>0) | E[u0|z>0] | E[u1|z>0] | E[u2|z>0] | std(u1|z>0) | slope_u1_at_cond")
# Center pixel (dy=0, dx=0) indices in coords:
# For c in 0,1,2: dy=-1,0,1 (idx 1), dx=-2,-1,0,1,2 (idx 2) => offset = c*15 + 1*5 + 2 = c*15 + 7
center_idx = [c * 15 + 7 for c in range(3)]
u_std_uncond = np.sqrt(np.diag(R_vv)[center_idx]) / 4.0  # std of u+noise in [0,1] units
# Actually use noiseless u variance: C_uu * R_bb[0,0] / 16
for i, s_src, rc, r35, rinf in per_ch:
    w = c1w[i].reshape(45)
    beta = c1b[i] / s_src
    pz = norm.cdf(beta)
    mills = norm.pdf(beta) / max(pz, 1e-12)
    # Cov(x_u(center), z_i) = (R_vp @ w)[center_idx]
    cov_uz = (R_vp @ w)[center_idx] / 4.0  # in u-units (0..1)
    mean_u_cond = 0.5 + (cov_uz / s_src) * mills
    # Uncond var of u_c (noiseless) = (R_vv[idx,idx] - sigma_eta2)/16
    var_u = (np.diag(R_vv)[center_idx] - sigma_eta2) / 16.0
    var_u_cond = np.maximum(1e-6, var_u - (cov_uz / s_src)**2 * mills * (mills + beta))
    # Slope dv1/dy1 at E[u1|z>0]:
    y1_cond = 0.5 * (2 * np.clip(mean_u_cond[1], 0.05, 0.95)) ** gamma[1]
    slope1 = (1.0 / gamma[1]) * (2 * y1_cond) ** (1.0 / gamma[1] - 1.0)
    print(f"{i:2d} | {s_src:7.3f} | {rc:6.3f} | {r35:6.3f} | {rinf:6.3f} | {pz:6.3f} | "
          f"{mean_u_cond[0]:9.3f} | {mean_u_cond[1]:9.3f} | {mean_u_cond[2]:9.3f} | "
          f"{np.sqrt(var_u_cond[1]):11.3f} | {slope1:16.3f}")
