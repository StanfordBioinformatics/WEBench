# WHY: Inspect conv1 spatial/color structure, conv2's dependence on each conv1 channel, the exact gamma linearization error across the RGB cube, and structural properties of deeper layers.
import numpy as np

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']
blur = W['cam_blur']

print("=== 1. GAMMA LINEARIZATION ERROR OVER THE RGB CUBE ===")
# Check best linear approximation v_c(y_c) = a_c * y_c + d_c
# Compare: (i) Taylor at y=0.5, (ii) L2-optimal over uniform u in [u_min, u_max],
# (iii) L2-optimal weighted by realistic natural-image u distribution (Beta(2,2) on p -> narrower on u)
u_half = 0.5 * A.sum(axis=1)
for mode in ['taylor_0.5', 'unif_u', 'beta22_p']:
    slopes = np.zeros(3)
    intercepts = np.zeros(3)
    for c in range(3):
        u_min, u_max = 0.5 - u_half[c], 0.5 + u_half[c]
        us = np.linspace(u_min, u_max, 2001)
        ys = 0.5 * (2 * us) ** gamma[c]
        if mode == 'taylor_0.5':
            slopes[c] = 1.0 / gamma[c]
            intercepts[c] = 0.5 - slopes[c] * 0.5
        elif mode == 'unif_u':
            p1 = np.polyfit(ys, us, 1)
            slopes[c], intercepts[c] = p1[0], p1[1]
        elif mode == 'beta22_p':
            # Normalized t in [0, 1] across u range, weight t*(1-t) (Beta(2,2))
            t = (us - u_min) / (u_max - u_min)
            w = t * (1 - t) + 1e-12
            p1 = np.polyfit(ys, us, 1, w=np.sqrt(w))
            slopes[c], intercepts[c] = p1[0], p1[1]
    print(f"\nMode: {mode}")
    print("  slopes:", np.round(slopes, 4), "intercepts:", np.round(intercepts, 4))
    # Evaluate reconstructed b_hat for representative flat RGB colors p
    test_colors = {
        'black(0.05)': np.array([0.05, 0.05, 0.05]),
        'dark(0.15) ': np.array([0.15, 0.15, 0.15]),
        'mid(0.50)  ': np.array([0.50, 0.50, 0.50]),
        'light(0.85)': np.array([0.85, 0.85, 0.85]),
        'white(0.95)': np.array([0.95, 0.95, 0.95]),
        'red(0.8,0.2,0.2)': np.array([0.8, 0.2, 0.2]),
        'brown(.5,.3,.15)': np.array([0.5, 0.3, 0.15]),
        'cream(.85,.8,.65)': np.array([0.85, 0.8, 0.65]),
    }
    for name, p in test_colors.items():
        u = 0.5 + A @ (p - 0.5)
        y = 0.5 * (2 * u) ** gamma
        v_hat = slopes * y + intercepts
        b_hat = 0.5 + A_inv @ (v_hat - 0.5)
        err_b = b_hat - p
        # Local slope Jacobian db_hat / db = A_inv @ diag(slopes * dy/du) @ A
        # where dy_c/du_c = gamma_c * (2 u_c)^(gamma_c - 1)
        dy_du = gamma * (2 * u) ** (gamma - 1)
        J = A_inv @ np.diag(slopes * dy_du) @ A
        print(f"  {name}: err_b=[{err_b[0]:+.3f},{err_b[1]:+.3f},{err_b[2]:+.3f}], "
              f"diag(J)=[{J[0,0]:.2f},{J[1,1]:.2f},{J[2,2]:.2f}]")

print("\n=== 2. PIECEWISE LINEAR (2-PIECE & 3-PIECE) APPROX ERROR FOR GAMMA ===")
for c in range(3):
    u_min, u_max = 0.5 - u_half[c], 0.5 + u_half[c]
    us = np.linspace(u_min, u_max, 2001)
    ys = 0.5 * (2 * us) ** gamma[c]
    # 2-piece ReLU: a + b*y + d*ReLU(y - t)
    best_rms = 1e9
    best_params = None
    for t in np.linspace(ys[50], ys[-50], 100):
        X = np.column_stack([np.ones_like(ys), ys, np.maximum(0, ys - t)])
        coef, _, _, _ = np.linalg.lstsq(X, us, rcond=None)
        rms = np.sqrt(np.mean((X @ coef - us)**2))
        if rms < best_rms:
            best_rms = rms
            best_params = (t, coef, np.max(np.abs(X @ coef - us)))
    print(f"Ch {c}: 2-piece knot y_t={best_params[0]:.4f}, rms_err_v={best_rms:.5f}, max_err_v={best_params[2]:.5f}, coef={np.round(best_params[1], 4)}")

print("\n=== 3. CONV1 RANK/COLOR STRUCTURE & CONV2 DEPENDENCE ===")
# Check spatial-color rank of each conv1 filter: reshape (3, 15) and SVD
print("ch |  s1/all  | ||w1|| | ||w2_in|| | ||w1||*||w2_in|| | sum_c2_abs_dc | max_cos_with_other")
w1_flat = c1w.reshape(32, -1)
w1_unit = w1_flat / np.linalg.norm(w1_flat, axis=1, keepdims=True)
cos_mat = w1_unit @ w1_unit.T
np.fill_diagonal(cos_mat, 0)
c2_dc = c2w.sum(axis=(2, 3)) # (64, 32)
for i in range(32):
    sv = np.linalg.svd(c1w[i].reshape(3, 15), compute_uv=False)
    r1 = sv[0]**2 / np.sum(sv**2)
    n1 = np.linalg.norm(c1w[i])
    n2 = np.linalg.norm(c2w[:, i])
    dc2 = np.linalg.norm(c2_dc[:, i])
    mc = np.max(np.abs(cos_mat[i]))
    print(f"{i:2d} | {r1:8.3f} | {n1:6.3f} | {n2:9.3f} | {n1*n2:16.3f} | {dc2:13.3f} | {mc:18.3f}")

print("\n=== 4. CHECK EFFECTIVE RECEPTIVE FIELD & SPATIAL CONTENT OF CONV2 ===")
# For conv2_w (64, 32, 5, 3), look at energy distribution across 5x3 spatial positions
c2_sp_energy = np.sum(c2w**2, axis=(0, 1))
print("conv2_w spatial energy (5x3):\n", np.round(c2_sp_energy / c2_sp_energy.sum(), 4))
c1_sp_energy = np.sum(c1w**2, axis=(0, 1))
print("conv1_w spatial energy (3x5):\n", np.round(c1_sp_energy / c1_sp_energy.sum(), 4))

print("\n=== 5. CHECK DEEPER LAYERS (CONV4 RESIDUAL, FC1, FC2, ATTN_Q) ===")
print("fc2_w row norms (per class 0..11):", np.round(np.linalg.norm(W['fc2_w'], axis=1), 4))
print("fc2_b (per class 0..11):", np.round(W['fc2_b'], 4))
