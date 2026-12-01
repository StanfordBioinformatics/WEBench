# WHY: Check 1D scalar ReLU+gamma accuracy for global vs activation-region linearization, verify consistent conv2 covariance adaptation with per-channel gamma, and verify exact weight tensor indexing conventions.
import numpy as np
from scipy.stats import norm

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

# === 1. EXACT 1D SCALAR CAMERA + RELU TEST (pure scalar camera equation, NO network) ===
# Take channel B (most curved with large range: gamma=0.5625, mu_u=0.4375, std_u=0.20)
# Test 4 scalar linear functions z = w * x_u + b (bright detector w=+1, dark detector w=-1, with b=0 or b=-0.3)
print("=== 1. EXACT 1D SCALAR CAMERA + RELU ACCURACY (Channel B, nonlinear gamma) ===")
c = 2  # B
u_lo = 0.5 - 0.5 * row_sums[c]; u_hi = 0.5 + 0.5 * row_sums[c]
u_mean = 0.4375; u_std = 0.195
m_t = (u_mean - u_lo) / (u_hi - u_lo); v_t = (u_std / (u_hi - u_lo))**2
common = m_t * (1 - m_t) / v_t - 1.0
t = np.linspace(0.001, 0.999, 1000)
u_grid = u_lo + (u_hi - u_lo) * t
pu = (t**(m_t*common - 1)) * ((1 - t)**((1-m_t)*common - 1)); pu /= pu.sum()
xu = 4.0 * (u_grid - 0.5)
gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
gh_z = np.sqrt(2.0) * gh_x; gh_p = gh_w / np.sqrt(np.pi)
sig_u = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u_grid)
v_mat = np.clip(u_grid[:, None] + sig_u[:, None] * gh_z[None, :], 0.0, 1.0)
xy_mat = 4.0 * (0.5 * (2.0 * v_mat)**cam_gamma[c] - 0.5)
Ey_u = xy_mat @ gh_p

# Global linear fit x_y ≈ s_g * x_u + d_g
mxu = np.sum(pu * xu); mxy = np.sum(pu * Ey_u)
vxu = np.sum(pu * (xu - mxu)**2)
s_g = np.sum(pu * (xu - mxu) * (Ey_u - mxy)) / vxu
d_g = mxy - s_g * mxu

for w_sign, b_val, name in [(+1.0, 0.0, "Bright (b=0)"), (+1.0, -0.3, "Bright (b=-0.3)"),
                             (-1.0, 0.0, "Dark   (b=0)"), (-1.0, -0.3, "Dark   (b=-0.3)")]:
    z_true = w_sign * (xu - mxu) + b_val
    a_true = np.maximum(z_true, 0.0)
    var_a_true = np.sum(pu * (a_true - np.sum(pu * a_true))**2)

    # Global linear inverse:
    xu_hat_g = (xy_mat - d_g) / s_g
    a_g = np.maximum(w_sign * (xu_hat_g - mxu) + b_val, 0.0)
    mse_g = np.sum(pu[:, None] * gh_p[None, :] * (a_g - a_true[:, None])**2)

    # Active-region linear fit (exact regression of Ey_u on xu restricted to {z_true > 0}):
    mask = z_true > 0
    pu_act = pu * mask; pu_act /= pu_act.sum()
    mxu_a = np.sum(pu_act * xu); mxy_a = np.sum(pu_act * Ey_u)
    vxu_a = np.sum(pu_act * (xu - mxu_a)**2)
    s_a = np.sum(pu_act * (xu - mxu_a) * (Ey_u - mxy_a)) / vxu_a
    d_a = mxy_a - s_a * mxu_a
    xu_hat_a = (xy_mat - d_a) / s_a
    a_a = np.maximum(w_sign * (xu_hat_a - mxu) + b_val, 0.0)
    mse_a = np.sum(pu[:, None] * gh_p[None, :] * (a_a - a_true[:, None])**2)

    # Also test weighted by a_true^2 (or a_true) or half-step w_act=0.5!
    s_h = 0.5*(s_g + s_a); d_h = 0.5*(d_g + d_a)
    xu_hat_h = (xy_mat - d_h) / s_h
    a_h = np.maximum(w_sign * (xu_hat_h - mxu) + b_val, 0.0)
    mse_h = np.sum(pu[:, None] * gh_p[None, :] * (a_h - a_true[:, None])**2)

    # Check noiseless (pure gamma nonlinearity MSE only!)
    a_g0 = np.maximum(w_sign * ((Ey_u - d_g)/s_g - mxu) + b_val, 0.0)
    a_a0 = np.maximum(w_sign * ((Ey_u - d_a)/s_a - mxu) + b_val, 0.0)
    mse_g0 = np.sum(pu * (a_g0 - a_true)**2)
    mse_a0 = np.sum(pu * (a_a0 - a_true)**2)

    print(f"  {name:16s}: relMSE(tot) glob={mse_g/var_a_true:.5f}, half={mse_h/var_a_true:.5f}, act={mse_a/var_a_true:.5f} | "
          f"gamma-only relMSE: glob={mse_g0/var_a_true:.5f} -> act={mse_a0/var_a_true:.5f} ({mse_a0/mse_g0:.2f}x!!)")

# === 2. VERIFY CROSS-CORRELATION INDEXING OF CONV1 & CONV2 ===
# Check: conv1_w has shape (32, 3, 3, 5).
# Cross-correlation at output position (oy, ox) with stride 2, padding (1, 2):
#   input_y = 2*oy - 1 + ky  (ky in 0, 1, 2 => dy = ky - 1 in -1, 0, +1)
#   input_x = 2*ox - 2 + kx  (kx in 0, 1, 2, 3, 4 => dx = kx - 2 in -2, -1, 0, +1, +2)
# Check: conv2_w has shape (64, 32, 5, 3).
# Cross-correlation at output position (oy2, ox2) with stride 2, padding (2, 1):
#   c1_y = 2*oy2 - 2 + ky2  (ky2 in 0..4 => dy2 = ky2 - 2 in -2, -1, 0, +1, +2)
#   c1_x = 2*ox2 - 1 + kx2  (kx2 in 0..2 => dx2 = kx2 - 1 in -1, 0, +1)
# So c1 output at (c1_y, c1_x) has image center (2*c1_y, 2*c1_x), i.e., relative to (2*2*oy2, 2*2*ox2),
# offset is (2*dy2, 2*dx2) = (2*(ky2-2), 2*(kx2-1))!
# And inside that c1 filter, tap (ky, kx) reads image pixel offset (2*dy2 + dy, 2*dx2 + dx)!!
# Check our pts35 ordering:
#   pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
#   In C-order reshape of (3, 3, 5) -> (45,): index is c*15 + (dy+1)*5 + (dx+2).
#   Matches np.kron(Sigma_rgb, R_sp) where R_sp has rows/cols ordered by pts35!
# Check our conv2 flatten ordering:
#   c2_w shape (64, 32, 5, 3) -> reshape(64, 480): index is ch*15 + (dy2+2)*3 + (dx2+1).
#   Matches build_L output shape (32, 5, 3, 3, n_img) -> reshape(480, 3*n_img)!
# Let's assert these two orderings programmatically!
test_w1 = np.arange(32*3*3*5).reshape(32, 3, 3, 5)
flat_w1 = test_w1.reshape(32, 45)
for c_i in range(3):
    for p_i, (dy, dx) in enumerate(pts35):
        assert flat_w1[0, c_i*15 + p_i] == test_w1[0, c_i, dy+1, dx+2]

test_w2 = np.arange(64*32*5*3).reshape(64, 32, 5, 3)
flat_w2 = test_w2.reshape(64, 480)
for ch in range(32):
    for iky, ky in enumerate([-2, -1, 0, 1, 2]):
        for ikx, kx in enumerate([-1, 0, 1]):
            assert flat_w2[0, ch*15 + iky*3 + ikx] == test_w2[0, ch, iky, ikx]

# Also check cam_blur symmetry!
assert np.allclose(cam_blur, cam_blur[::-1]), "cam_blur must be symmetric!"
print("\nAll tensor indexing & symmetry assertions PASSED!")
