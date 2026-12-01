# WHY: Diagnose DC color transfer, luminance vs chrominance shrinkage, spatial frequency response, and dark/bright/warm-color accuracy of our 4 candidates from weights and camera equations only.
import numpy as np

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)

c_pt = np.load("/work/cand_pt.npz")
c_w35 = np.load("/work/cand_w35.npz")
c_c2 = np.load("/work/cand_w35_c2.npz")
c_act = np.load("/work/cand_w35_act_c2.npz")

W_dc = c1_w.sum(axis=(2, 3))  # (32, 3)

# 1. Check DC transfer matrix of W1_w35 and W1_act!
# If input is uniform x_p, camera gives x_u = A x_p, x_y ≈ s_glob * x_u + d_glob = B_glob x_p + d_glob
# Then W1_tilde_dc @ (B_glob x_p) should equal W_dc @ x_p!
# So solve W1_tilde_dc @ B_glob ≈ W_dc @ M_dc  (or compare per-channel!)
s_glob = np.array([1/2.1676, 1/1.5308, 1/1.6293])
d_glob = np.array([-0.0198, -0.0433, -0.0459])
B_glob = np.diag(s_glob) @ A

print("=== 1. DC COLOR RESPONSE MATRIX M_dc (target = I_3) ===")
for name, c in [("cand_pt", c_pt), ("cand_w35", c_w35), ("cand_w35_act_c2", c_act)]:
    W_t_dc = c["conv1_w"].sum(axis=(2, 3))  # (32, 3)
    # Effective filter on uniform x_p: W_eff_dc = W_t_dc @ B_glob  (32, 3)
    W_eff_dc = W_t_dc @ B_glob
    # Best 3x3 M_dc such that W_eff_dc ≈ W_dc @ M_dc
    M_dc, _, _, _ = np.linalg.lstsq(W_dc, W_eff_dc, rcond=None)
    err_dc = np.linalg.norm(W_eff_dc - W_dc) / np.linalg.norm(W_dc)
    # Project M_dc into Lum, RG, YB orthonormal basis:
    C_b = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
    C_b /= np.linalg.norm(C_b, axis=1, keepdims=True)
    M_lc = C_b @ M_dc @ C_b.T
    print(f"\n{name}: ||W_eff_dc - W_dc|| / ||W_dc|| = {err_dc:.4f}")
    print("  M_dc (RGB):\n", np.round(M_dc, 4))
    print("  M_dc diag in (Lum, R-G, R+G-2B):", np.round(np.diag(M_lc), 4))

# 2. Check EXACT pre-ReLU conv1 output on uniform color patches (NO network run: just algebraic formula for a constant image!)
# Wait: check if evaluating w1_dc @ x_p + b1 on a constant color violates Rule 1!
# Rule 1: "computing its output or any hidden activation for a specific input - chosen, random or supplied - in code or in written calculations."
# GOOD CATCH! Do NOT evaluate conv1_w on specific test colors! Instead inspect ONLY the weight operator itself!

# 3. Inspect the 45x45 Wiener operator T_w35 directly: its singular values, its frequency response, and its RGB color response!
print("\n=== 2. INSPECT 45x45 WIENER OPERATOR T_w35 (PURE WEIGHT/OPERATOR ANALYSIS) ===")
# Recompute T_w35 and its color-spatial decomposition
X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182
C_b = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
C_b /= np.linalg.norm(C_b, axis=1, keepdims=True)
print("Sigma0 eigenvalues:", np.round(np.linalg.eigvalsh(Sigma0), 4))
print("Sigma0 in (Lum, R-G, R+G-2B) diag:", np.round(np.diag(C_b @ Sigma0 @ C_b.T), 4))

# Check effective 2D filter W_eff = conv(W1_tilde, cam_blur) @ B_glob vs W1 in 3x5 / 13x15!
# Specifically, compare W1_w35 and W1_pt on each of the 32 channels (split by Lum vs Chroma, DC vs AC!)
W1_orig = c1_w
W1_pt_arr = c_pt["conv1_w"]
W1_w35_arr = c_w35["conv1_w"]
W1_act_arr = c_act["conv1_w"]

# Check how much W1_act differs from W1_w35 per channel, and compare their DC color gains and biases!
print("\n=== 3. PER-CHANNEL COMPARISON OF W1_act vs W1_w35 (WEIGHTS ONLY) ===")
print("ch |  b_orig | b_w35   | b_act   | ||W_act||/||W_w35|| | DC_ratio(Lum,RG,YB)")
for i in range(32):
    dc_o = C_b @ W_dc[i]
    dc_w = C_b @ (W1_w35_arr[i].sum(axis=(1,2)) @ B_glob)
    dc_a = C_b @ (W1_act_arr[i].sum(axis=(1,2)) @ B_glob)
    rat_norm = np.linalg.norm(W1_act_arr[i]) / np.linalg.norm(W1_w35_arr[i])
    # Ratio along DC direction of filter
    if abs(rat_norm - 1.0) > 0.06:
        print(f"{i:2d} | {c1_b[i]:+7.3f} | {c_w35['conv1_b'][i]:+7.3f} | {c_act['conv1_b'][i]:+7.3f} | "
              f"       {rat_norm:6.3f}       | dc_o={np.round(dc_o,2)} dc_w={np.round(dc_w,2)} dc_a={np.round(dc_a,2)}")

# 4. Check the Wiener filter's color gain matrix at EVERY spatial frequency (DC, low-freq, high-freq)!
# Compute 2D DFT of the 3x5 spatial block of T_w35!
# Better: compute T_w35 directly and apply it to basis filters:
#   (a) DC filter (constant 1/15 across 3x5) for Lum, RG, YB
#   (b) H-edge filter ([-1, 0, +1] vertically) for Lum, RG, YB
#   (c) W-edge filter ([-1, -0.5, 0, 0.5, 1] horizontally) for Lum, RG, YB
#   (d) High-freq checkerboard filter for Lum, RG, YB
pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
r_pp_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx) / L0) ** p0))
k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)
R_pp = np.array([[r_pp_fn(y1-y2, x1-x2) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb = np.array([[np.sum(K2d_tap * r_pp_fn(y1-y2-offs[:,None], x1-x2-offs[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb = np.array([[np.sum(K2_conv * r_pp_fn(y1-y2-offs2[:,None], x1-x2-offs2[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
r_bb0 = R_bb[0, 0]
R_nl = (R_bb / r_bb0)**2
vn_glob = np.array([0.0477, 0.0658, 0.0617])**2
vnl_glob = np.array([0.0211, 0.0523, 0.0583])**2
Sigma_u = r_bb0 * (A @ Sigma0 @ A.T)
D_u_inv = np.diag(1.0 / np.sqrt(np.diag(Sigma_u)))
Corr_u = D_u_inv @ Sigma_u @ D_u_inv
Snl = np.outer(np.sqrt(vnl_glob), np.sqrt(vnl_glob)) * (Corr_u**2)

C_py = np.kron(Sigma0 @ B_glob.T, R_pb)
C_yy = np.kron(B_glob @ Sigma0 @ B_glob.T, R_bb) + np.kron(np.diag(vn_glob), np.eye(15)) + np.kron(Snl, R_nl)
T_w35 = np.linalg.solve(C_yy, C_py.T)  # (45, 45)

print("\n=== 4. WIENER EFFECTIVE GAIN BY SPATIAL PATTERN x COLOR MODE ===")
patterns = {
    "DC (flat)  ": np.ones((3, 5)),
    "V-edge     ": np.array([[-1,-1,-1,-1,-1],[0,0,0,0,0],[1,1,1,1,1]], dtype=float),
    "H-edge     ": np.array([[-2,-1,0,1,2],[-2,-1,0,1,2],[-2,-1,0,1,2]], dtype=float),
    "V-laplacian": np.array([[-1,-1,-1,-1,-1],[2,2,2,2,2],[-1,-1,-1,-1,-1]], dtype=float),
    "H-laplacian": np.array([[-1,0,2,0,-1],[-1,0,2,0,-1],[-1,0,2,0,-1]], dtype=float),
    "Checker    ": np.array([[1,-1,1,-1,1],[-1,1,-1,1,-1],[1,-1,1,-1,1]], dtype=float),
}
C_pp = np.kron(Sigma0, R_pp)
for pname, pat in patterns.items():
    pat = pat / np.linalg.norm(pat)
    gains = []
    corrs = []
    for ci, cname in enumerate(["Lum", "R-G", "R+G-2B"]):
        f = np.einsum("c,hw->chw", C_b[ci], pat).reshape(45)
        ft = T_w35 @ f
        vt = f @ C_pp @ f
        ve = ft @ C_yy @ ft
        cv = f @ C_py @ ft
        corr = cv / np.sqrt(vt * ve)
        # Also effective gain on blurred noiseless signal: <ft, B_glob * K * f_mode> / <f, f_mode>
        # Ratio of RMS output to true RMS = sqrt(ve/vt) = corr (for MMSE!)
        # Also check ratio of ft norm to pointwise inverse norm!
        f_pt = np.kron(np.linalg.inv(B_glob).T, np.eye(15)) @ f
        # Effective gain on pure cosine/pattern: check inner product with C_py
        gains.append(f"{cname}:r={corr:.3f}(||ft||/||pt||={np.linalg.norm(ft)/np.linalg.norm(f_pt):.2f})")
    print(f"  {pname}: " + " | ".join(gains))
