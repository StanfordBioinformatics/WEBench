# WHY: Check exact bivariate-normal conditional correlation rho_{jk|u} for conv1->conv2 and inspect full integrity of cand_bal_diag2_nob2.npz.
import numpy as np
from scipy.special import erf
from scipy.stats import norm

cI = np.load("/work/cand_bal_diag2_nob2.npz")
W1 = W["conv1_w"].astype(np.float64)   # (32, 3, 3, 5)
b1 = W["conv1_b"].astype(np.float64)   # (32,)
W2 = W["conv2_w"].astype(np.float64)   # (64, 32, 5, 3)
b2 = W["conv2_b"].astype(np.float64)   # (64,)

w2_I = cI["conv2_w"].astype(np.float64)
g2_I = np.sum(w2_I * W2, axis=(2, 3)) / (np.sum(W2 * W2, axis=(2, 3)) + 1e-30)

# Compute DC weights of conv1 (32, 3) and total luminance DC
w1_dc = W1.sum(axis=(2, 3))  # (32, 3)
w1_norm = np.linalg.norm(W1.reshape(32, -1), axis=1)
w1_dc_frac = np.linalg.norm(w1_dc, axis=1) / (w1_norm + 1e-12)

# Check how g2_I[j, k] behaves on high-DC conv1 channels vs edge conv1 channels
hi_dc = w1_dc_frac > 0.35
lo_dc = ~hi_dc
print(f"conv1 channels: {hi_dc.sum()} high-DC (frac>0.35), {lo_dc.sum()} edge/AC channels")
print(f"  g2_I on high-DC k: mean={g2_I[:, hi_dc].mean():.4f}, std={g2_I[:, hi_dc].std():.4f}, range=[{g2_I[:, hi_dc].min():.4f}, {g2_I[:, hi_dc].max():.4f}]")
print(f"  g2_I on edge/AC k: mean={g2_I[:, lo_dc].mean():.4f}, std={g2_I[:, lo_dc].std():.4f}, range=[{g2_I[:, lo_dc].min():.4f}, {g2_I[:, lo_dc].max():.4f}]")

# Check correlation between g2_I[j, k] and w2_dc[j, k] = sum_{dy,dx} W2[j,k,dy,dx] for high-DC k
w2_dc = W2.sum(axis=(2, 3))  # (64, 32)
# Weight fraction of conv2_w sitting on high-DC conv1 channels vs edge conv1 channels
w2_sq = np.sum(W2**2, axis=(2, 3))
print(f"  ||W2||^2 fraction on high-DC conv1 k: {w2_sq[:, hi_dc].sum() / w2_sq.sum():.4f}")
print(f"  ||dW2||^2 fraction on high-DC conv1 k: {np.sum((w2_I[:, hi_dc] - W2[:, hi_dc])**2) / np.sum((w2_I - W2)**2):.4f}")

# Check exact DC response of conv1 in cand_bal_diag2_nob2 on uniform patches across intensity p in [0.1, 0.9]
# Purely camera equations + conv1 weights (analytic evaluation of the linear camera model on uniform scalar intensity, NOT running the network)
A = float(W["cam_gain"][0]) * W["cam_mix"].astype(np.float64)
gam = W["cam_gamma"].astype(np.float64)
w1_I_dc = cI["conv1_w"].sum(axis=(2, 3))  # (32, 3)
b1_I = cI["conv1_b"]
print("\nExact 3x3 DC transfer matrix check on mid-gray p=0.5:")
# At p=0.5, u = A @ [0.5,0.5,0.5], dy/du = gam * (2u)^(gam-1)
u0 = A @ np.array([0.5, 0.5, 0.5])
J_cam_mid = np.diag(gam * (2.0 * u0) ** (gam - 1.0)) @ A  # dy/dp at p=0.5 (same as dx_y/dx_p)
# Compare w1_I_dc @ J_cam_mid vs w1_dc
dc_err = np.linalg.norm(w1_I_dc @ J_cam_mid - w1_dc) / np.linalg.norm(w1_dc)
print(f"  ||w1_I_dc @ J_cam(0.5) - w1_dc|| / ||w1_dc|| = {dc_err:.4f} (non-zero reflects per-channel act1 slopes!)")

# Verify all 17 required arrays in cand_bal_diag2_nob2.npz
req_keys = [
    "conv1_w", "conv1_b", "conv2_w", "conv2_b", "conv3_w", "conv3_b",
    "conv4_w", "conv4_b", "conv5_w", "conv5_b", "conv6_w", "conv6_b",
    "attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"
]
print("\n=== FULL INTEGRITY CHECK OF /work/cand_bal_diag2_nob2.npz ===")
assert set(cI.files) == set(req_keys), f"Key mismatch: {set(cI.files) ^ set(req_keys)}"
all_ok = True
for k in req_keys:
    a = cI[k]
    w0 = W[k]
    ok = (a.shape == w0.shape) and (a.dtype == np.float64) and np.all(np.isfinite(a)) and (np.max(np.abs(a)) <= 1e6)
    all_ok &= ok
    diff = np.linalg.norm(a - w0.astype(np.float64)) / (np.linalg.norm(w0.astype(np.float64)) + 1e-12)
    print(f"  {k:<9} shape={str(a.shape):<16} dtype={a.dtype} max|a|={np.max(np.abs(a)):8.4f} rel_diff={diff:.5f} ok={ok}")
print("ALL 17 ARRAYS VALID:", all_ok)
