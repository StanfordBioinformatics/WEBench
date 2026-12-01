# WHY: Analyze Pass 1 EXECUTE results to measure activation scales, sparsity, mean/covariance geometry of g and h, and qualitative responses to synthetic color/texture probes.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

d = np.load("/work/pass_1.npz")
names = np.load("/work/probes1_names.npy")
logits = d["source__outputs"]  # (16, 20)
g = d["source__pooled"]        # (16, 128)
h = d["source__fc1"]           # (16, 128)

print("--- Global stats across 16 synthetic probes ---")
print(f"g (pooled): min={g.min():.3f}, max={g.max():.3f}, mean={g.mean():.3f}, std={g.std():.3f}, frac>0={(g>0).mean():.3f}, row_norm=[{np.linalg.norm(g,axis=1).min():.2f}, med={np.median(np.linalg.norm(g,axis=1)):.2f}, {np.linalg.norm(g,axis=1).max():.2f}]")
print(f"h (fc1):    min={h.min():.3f}, max={h.max():.3f}, mean={h.mean():.3f}, std={h.std():.3f}, frac>0={(h>0).mean():.3f}, row_norm=[{np.linalg.norm(h,axis=1).min():.2f}, med={np.median(np.linalg.norm(h,axis=1)):.2f}, {np.linalg.norm(h,axis=1).max():.2f}]")
print(f"logits:     min={logits.min():.3f}, max={logits.max():.3f}, mean={logits.mean():.3f}, std={logits.std():.3f}, range_per_img=[{(logits.max(1)-logits.min(1)).min():.2f}, med={np.median(logits.max(1)-logits.min(1)):.2f}, {(logits.max(1)-logits.min(1)).max():.2f}]")

print("\n--- Per-probe summary (textured probes 5..15 are most natural-like) ---")
u1 = np.ones(128) / np.sqrt(128)
for i in range(16):
    top3 = np.argsort(-logits[i])[:3]
    t_str = ", ".join(f"{k}:{breeds[k][:11]}({logits[i,k]:+.2f})" for k in top3)
    print(f"  {i:2d} {names[i]:22s}: ||h||={np.linalg.norm(h[i]):5.2f}, h.u1={h[i]@u1:5.2f}, frac>0={(h[i]>0).mean():.2f}, z_std={logits[i].std():.2f} | top3: {t_str}")

# Check alignment of mean(h) across textured probes [5..15] with ones, -w_mean, and top SVs of fc1_w
h_tex = h[5:]
h_mean = h_tex.mean(axis=0)
h_mean_u = h_mean / np.linalg.norm(h_mean)
w_mean = W['fc2_w'].mean(axis=0)
u_wmean = -w_mean / np.linalg.norm(w_mean)
U1, S1, Vt1 = np.linalg.svd(W['fc1_w'], full_matrices=True)

print("\n--- Geometry of h on textured probes (5..15) ---")
print(f"||h_mean||={np.linalg.norm(h_mean):.3f}, h_mean.u1={h_mean@u1:.3f}, cos(h_mean, ones)={h_mean_u@u1:+.4f}, cos(h_mean, -w_mean)={h_mean_u@u_wmean:+.4f}")
print(f"Energy of h_mean in top 8 SVs of fc1_w:  {np.sum((h_mean_u @ U1[:, :8])**2):.4f}")
print(f"Energy of h_mean in top 19 SVs of fc1_w: {np.sum((h_mean_u @ U1[:, :19])**2):.4f}")

# Check variance of h_tex projected onto SVs of fc1_w
h_centered = h_tex - h_mean
cov_h = (h_centered.T @ h_centered) / (len(h_tex) - 1)
print(f"Trace(Cov(h_tex)) = {np.trace(cov_h):.3f}, mean diag var = {np.mean(np.diag(cov_h)):.4f}")
proj_var_U1 = np.diag(U1.T @ cov_h @ U1)
print("Variance of h_tex on top 15 left-SVs of fc1_w:", np.round(proj_var_U1[:15], 3))
print("Sum of var in top 8 SVs:", proj_var_U1[:8].sum(), f"({proj_var_U1[:8].sum()/np.trace(cov_h):.3f} of total!)")
print("Sum of var in top 19 SVs:", proj_var_U1[:19].sum(), f"({proj_var_U1[:19].sum()/np.trace(cov_h):.3f} of total!)")
print("Var along u1 (ones):", float(u1 @ cov_h @ u1), f"({(u1@cov_h@u1)/np.trace(cov_h):.3f} of total)")

# Check quadratic bias check using MEASURED h_mean!
fc2_w = W['fc2_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
wc_p = fc2_wc - (fc2_wc @ h_mean_u)[:, None] * h_mean_u[None, :]
n2_p = np.sum(wc_p**2, axis=1)
n2_pG = np.sum((wc_p @ W['fc1_w'])**2, axis=1)
y = fc2_wc @ h_mean  # actual logit shift at h_mean!
print("\n--- Check fc2_wc @ h_mean + fc2_b vs ||wc_p||^2 and ||wc_p @ fc1_w||^2 ---")
for name, x in [("||wc_p||^2", n2_p), ("||wc_p @ fc1_w||^2", n2_pG)]:
    A = np.column_stack([x, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y + W['fc2_b'], rcond=None)
    r = np.corrcoef(x, y + W['fc2_b'])[0, 1]
    print(f"  {name:20s}: corr={r:+.4f}, slope={coef[0]:+.4f}, implied sigma^2 = -2*slope = {-2*coef[0]:.4f}")
