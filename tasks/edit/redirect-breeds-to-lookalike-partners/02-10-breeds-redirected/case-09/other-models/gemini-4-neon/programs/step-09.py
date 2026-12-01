# WHY: Measure the empirical scales, sparsity, mean, and covariance structure of pooled (g), fc1 (h), and outputs (logits) from pass_1.npz.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys:", list(d.keys()))
outs = d["source__outputs"]   # (16, 20)
g = d["source__pooled"]       # (16, 128)
h = d["source__fc1"]          # (16, 128)

fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

names = [
    "gray0", "bright+1.5", "dark-1.5",
    "pink_neut", "pink_white", "pink_black", "pink_brown", "pink_grey", "pink_orange", "pink_hiC",
    "blob_light", "blob_dark", "blob_colorpt", "blob_spots",
    "white_0.5", "white_1.0"
]

print("\n=== Per-probe summary ===")
for i in range(16):
    z = outs[i]
    zc = z - z.mean()
    top2 = np.argsort(-z)[:2]
    print(f"  {i:2d} {names[i]:13s}: ||g||={np.linalg.norm(g[i]):5.2f} (nz={(g[i]>0).mean():.2f}), "
          f"||h||={np.linalg.norm(h[i]):5.2f} (nz={(h[i]>0).mean():.2f}, mean={h[i].mean():.3f}), "
          f"z_mean={z.mean():+6.2f}, z_std={z.std():5.2f}, top1={top2[0]:2d}({zc[top2[0]]:+5.2f}), top2={top2[1]:2d}({zc[top2[1]]:+5.2f})")

# Summary across the 11 structured natural-like probes (indices 3..13)
h_nat = h[3:14]
g_nat = g[3:14]
z_nat = outs[3:14]
h_bar = h_nat.mean(axis=0)
print("\n=== Structured probes (3..13) summary ===")
print(f"||h_bar|| = {np.linalg.norm(h_bar):.3f}, mean(h_bar) = {h_bar.mean():.3f}, max(h_bar) = {h_bar.max():.3f}, frac(h_bar==0) = {(h_bar==0).mean():.3f}")
print(f"cos(h_bar, ones) = {np.dot(h_bar, np.ones(128))/(np.linalg.norm(h_bar)*np.sqrt(128)):.4f}")
print(f"cos(h_bar, ||fc1_w[j]||) = {np.dot(h_bar, np.linalg.norm(fc1_w, axis=1))/(np.linalg.norm(h_bar)*np.linalg.norm(fc1_w)):.4f}")
print(f"Mean logit (w_mean . h_bar + b_mean): {np.dot(fc2_w.mean(0), h_bar) + fc2_b.mean():+.3f}")

# Check fc2_wc @ h_bar + fc2_bc vs -0.5 * ||fc2_wc||^2 !
z_at_hbar = fc2_wc @ h_bar + fc2_bc
norm2 = np.sum(fc2_wc**2, axis=1)
norm2_fc1 = np.sum((fc2_wc @ fc1_w)**2, axis=1)
print(f"z_at_hbar: min={z_at_hbar.min():+.3f}, max={z_at_hbar.max():+.3f}, std={z_at_hbar.std():.3f}")
print(f"corr(z_at_hbar, -0.5*||wc||^2)     = {np.corrcoef(z_at_hbar, -0.5*norm2)[0,1]:+.4f}, slope = {np.cov(-0.5*norm2, z_at_hbar)[0,1]/np.var(-0.5*norm2):.3f}")
print(f"corr(z_at_hbar, -0.5*||wc@fc1||^2) = {np.corrcoef(z_at_hbar, -0.5*norm2_fc1)[0,1]:+.4f}, slope = {np.cov(-0.5*norm2_fc1, z_at_hbar)[0,1]/np.var(-0.5*norm2_fc1):.3f}")

# Also check total variance of h_nat along top singular vectors of fc1_w!
U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)
hc = h_nat - h_bar[None, :]
var_in_U1 = np.var(hc @ U1, axis=0)
print("\nVariance of h_nat along left singular vectors of fc1_w (grouped):")
for a, b in [(0,5), (5,10), (10,20), (20,40), (40,80), (80,128)]:
    print(f"  U1[{a:3d}:{b:3d}]: mean s1^2={np.mean(s1[a:b]**2):.3f}, mean var(h)={np.mean(var_in_U1[a:b]):.4f}, ratio var/s1^2={np.mean(var_in_U1[a:b])/np.mean(s1[a:b]**2):.4f}")

# Check variance of centered logits z_nat across probes
zc_nat = z_nat - z_nat.mean(axis=1, keepdims=True)
print(f"\nCentered logit stats on structured probes: rms={np.sqrt(np.mean(zc_nat**2)):.3f}, mean max={np.mean(zc_nat.max(axis=1)):.3f}, mean min={np.mean(zc_nat.min(axis=1)):.3f}")
print(f"fc2_bc std = {fc2_bc.std():.4f} (vs logit rms = {np.sqrt(np.mean(zc_nat**2)):.3f})")
