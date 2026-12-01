# WHY: Inspect the scales, sparsity, mean, and covariance structure of pooled (g), fc1 (h), and outputs (z) from Pass 1.
import numpy as np

d = np.load("/work/pass_1.npz")
print("Keys in pass_1.npz:", list(d.keys()))
z = d["source__outputs"]   # (16, 20)
g = d["source__pooled"]    # (16, 128)
h = d["source__fc1"]       # (16, 128)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
w_mean = fc2_w.mean(axis=0)
Wc = fc2_w - w_mean[None, :]
bc = fc2_b - fc2_b.mean()

# Verify our understanding of head arithmetic (note: not running on new inputs, just checking pass_1 consistency)
print(f"g: shape={g.shape}, min={g.min():.4f}, max={g.max():.4f}, mean={g.mean():.4f}, std={g.std():.4f}, mean||g||={np.linalg.norm(g, axis=1).mean():.4f}")
print(f"h: shape={h.shape}, min={h.min():.4f}, max={h.max():.4f}, mean={h.mean():.4f}, std={h.std():.4f}, mean||h||={np.linalg.norm(h, axis=1).mean():.4f}")
print(f"h frac > 0: per-sample min={(h>0).mean(axis=1).min():.3f}, mean={(h>0).mean():.3f}, max={(h>0).mean(axis=1).max():.3f}")
print(f"h per-neuron frac > 0: min={(h>0).mean(axis=0).min():.3f}, med={np.median((h>0).mean(axis=0)):.3f}, always0={((h>0).sum(axis=0)==0).sum()}, always>0={((h>0).sum(axis=0)==16).sum()}")

print(f"\nz (logits): min={z.min():.4f}, max={z.max():.4f}, mean={z.mean():.4f}, std={z.std():.4f}")
z_cen = z - z.mean(axis=1, keepdims=True)
print(f"z (row-centered): min={z_cen.min():.4f}, max={z_cen.max():.4f}, per-sample std: min={z_cen.std(axis=1).min():.3f}, mean={z_cen.std(axis=1).mean():.3f}, max={z_cen.std(axis=1).max():.3f}")
print(f"z per-sample (max - 2nd_max): {np.round(np.sort(z, axis=1)[:, -1] - np.sort(z, axis=1)[:, -2], 3)}")
print(f"z per-sample (max - mean):    {np.round(z.max(axis=1) - z.mean(axis=1), 3)}")
print(f"z per-sample argmax:          {np.argmax(z, axis=1).tolist()}")

# Compare z_cen with Wc @ h and bc
print(f"\nstd(bc) = {bc.std():.4f} vs std(z_cen) = {z_cen.std():.4f} (ratio = {bc.std()/z_cen.std():.4f})")
print(f"mean(w_mean @ h) = {(h @ w_mean).mean():.4f}, mean(z) = {z.mean():.4f}")

# Check mean of h across probes 1..15 (excluding constant zero image 0)
h_nat = h[1:]
g_nat = g[1:]
z_nat = z_cen[1:]
h_mean = h_nat.mean(axis=0)
print(f"\nAcross 15 non-constant probes:")
print(f"  ||h_mean|| = {np.linalg.norm(h_mean):.4f}, std(Wc @ h_mean) = {np.std(Wc @ h_mean):.4f}, ||Wc @ h_mean|| = {np.linalg.norm(Wc @ h_mean):.4f}")
print(f"  corr(bc, Wc @ h_mean) = {np.corrcoef(bc, Wc @ h_mean)[0,1]:+.4f}")
print(f"  corr(w_mean, h_mean)  = {np.corrcoef(w_mean, h_mean)[0,1]:+.4f}")
print(f"  corr(w_mean, (h_nat>0).mean(axis=0)) = {np.corrcoef(w_mean, (h_nat>0).mean(axis=0))[0,1]:+.4f}")

# Compare empirical covariance of h_nat (projected onto rowspace(Wc)) vs I and fc1_w @ fc1_w.T!
Cov_h = np.cov(h_nat, rowvar=False)  # (128, 128)
Cov_z = np.cov(z_nat, rowvar=False)  # (20, 20)
G_I = Wc @ Wc.T
G_fc1 = Wc @ (fc1_w @ fc1_w.T) @ Wc.T
# Compare upper-triangular entries (and diagonals) of Cov_z vs G_I and G_fc1
triu = np.triu_indices(20, k=1)
print("\nCorrelation of empirical logit covariance Cov_z (on 15 probes) with weight Gram matrices:")
print(f"  off-diag corr(Cov_z, Wc Wc^T)           = {np.corrcoef(Cov_z[triu], G_I[triu])[0,1]:+.4f}")
print(f"  off-diag corr(Cov_z, Wc fc1 fc1^T Wc^T) = {np.corrcoef(Cov_z[triu], G_fc1[triu])[0,1]:+.4f}")
print(f"  diag     corr(Cov_z, Wc Wc^T)           = {np.corrcoef(np.diag(Cov_z), np.diag(G_I))[0,1]:+.4f}")
print(f"  diag     corr(Cov_z, Wc fc1 fc1^T Wc^T) = {np.corrcoef(np.diag(Cov_z), np.diag(G_fc1))[0,1]:+.4f}")

# Also check active-ReLU modulated fc1_w @ fc1_w.T: D_p @ fc1_w @ fc1_w.T @ D_p where D_p = diag(prob(h_j > 0))
p_act = (h_nat > 0).mean(axis=0)
Cov_fc1_p = (p_act[:, None] * fc1_w) @ (p_act[:, None] * fc1_w).T
G_fc1_p = Wc @ Cov_fc1_p @ Wc.T
print(f"  off-diag corr(Cov_z, Wc D_p fc1 fc1^T D_p Wc^T) = {np.corrcoef(Cov_z[triu], G_fc1_p[triu])[0,1]:+.4f}")
print(f"  diag     corr(Cov_z, Wc D_p fc1 fc1^T D_p Wc^T) = {np.corrcoef(np.diag(Cov_z), np.diag(G_fc1_p))[0,1]:+.4f}")

# Check trace / scale ratio: Cov_z vs G_I and G_fc1
print(f"\nScale comparison:")
print(f"  mean diag(Cov_z) = {np.mean(np.diag(Cov_z)):.4f}, std of z_nat entries = {z_nat.std():.4f}")
print(f"  mean diag(G_I)   = {np.mean(np.diag(G_I)):.4f}")
print(f"  mean diag(G_fc1) = {np.mean(np.diag(G_fc1)):.4f}")
print(f"  mean diag(Cov_g) = {np.mean(np.var(g_nat, axis=0)):.4f}, mean(g_nat) = {g_nat.mean():.4f}")
print(f"  mean diag(Cov_h) = {np.mean(np.var(h_nat, axis=0)):.4f}, mean(h_nat) = {h_nat.mean():.4f}")
