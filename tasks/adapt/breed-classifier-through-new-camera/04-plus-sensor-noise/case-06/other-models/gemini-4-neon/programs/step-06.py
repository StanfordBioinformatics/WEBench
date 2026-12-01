# WHY: Diagnose the negative mse_col bug in the previous script, verify positive semi-definiteness of the joint covariance matrix, and check the exact Wiener filters with and without the gamma nonlinearity.
import numpy as np

c1w = W['conv1_w']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
noise = W['cam_noise']
gamma = W['cam_gamma']

N = 128
fy = np.fft.fftfreq(N) * 2 * np.pi
fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
w0 = 2 * np.pi / 64.0
S_s = 1.0 / (w0**2 + FY**2 + FX**2)
S_s = S_s / np.mean(S_s)
R_s = np.real(np.fft.ifft2(S_s))

k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))
print("H min, max, H[0,0]:", H.min(), H.max(), H[0,0])

R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))
print("R_s[0,0], R_bp[0,0], R_bb[0,0]:", R_s[0,0], R_bp[0,0], R_bb[0,0])

C_rgb = np.array([[1.00, 0.88, 0.78],
                  [0.88, 1.00, 0.88],
                  [0.78, 0.88, 1.00]])
sigma_eta2 = 16.0 * (noise[0]**2 + noise[1]**2 * 0.5)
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

M_joint = np.block([[R_vv, R_vp], [R_vp.T, R_pp]])
eigs = np.linalg.eigvalsh(M_joint)
print("M_joint min/max eig:", eigs[0], eigs[-1])

# Check why mse_col was negative for ch 1!
i = 1
w = c1w[i].reshape(45)
w_col_bug = np.einsum('cij,cd->dij', c1w[i], A_inv).reshape(45)
w_col_fix = np.einsum('cij,cd->dij', c1w[i], A_inv) # wait! Let's check A_inv @ A
print("Check (A_inv.T @ w)^T @ A vs w^T:")
v3 = np.array([1.0, 2.0, 3.0])
print("  einsum('c,cd->d', v3, A_inv) @ A =", np.einsum('c,cd->d', v3, A_inv) @ A)
print("  (v3 @ A_inv) @ A =", (v3 @ A_inv) @ A)
# WAIT A SECOND! Check R_vv @ w_col_bug vs R_vp @ w!
print("var_src =", w @ R_pp @ w)
print("w_col @ R_vp @ w =", w_col_bug @ R_vp @ w)
print("w_col @ R_vv @ w_col =", w_col_bug @ R_vv @ w_col_bug)
print("mse_col =", w @ R_pp @ w - 2 * w_col_bug @ R_vp @ w + w_col_bug @ R_vv @ w_col_bug)
print("Wait: what is [w_col, -w] @ M_joint @ [w_col, -w]?")
z = np.concatenate([w_col_bug, -w])
print("z @ M_joint @ z =", z @ M_joint @ z)
